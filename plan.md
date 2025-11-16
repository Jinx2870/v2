### 目标与范围
- **目标**: 将 V-JEPA 2 第二阶段（V-JEPA 2-AC）的训练数据由 DROID 机器人数据集替换为 Ego4D 视频数据，在不改动第一阶段编码器的前提下，对动作条件预测器（Action-Conditioned Predictor, AC Predictor）进行最小化工程改动的微调与评估。
- **范围**: 保持训练管线、损失（Teacher-forcing + Rollout）与模型结构基本不变；新增 Ego4D 数据适配层与配置，避免对现有代码产生回归影响。

### 关键约束与假设
- Ego4D 不提供机器人级的（动作、状态、外参）信号。本方案采用“零条件占位（zero-conditioning）”策略：
  - `actions` 形状 `[T-1, 7]`，全零张量。
  - `states` 形状 `[T, 7]`，全零张量。
  - `extrinsics` 形状 `[T, 7]`，全零张量；并在配置中设置 `use_extrinsics: false`，使预测器不使用外参通道（避免维度不匹配）。
- 输入帧变换与归一化沿用现有视频增强实现，输出 `buffer` 为 `[C, T, H, W]`。
- 训练/损失/优化器/分布式逻辑不修改，仅替换数据来源。

### 最小变更方案（高层）
- 新增一个 app：`app/vjepa_ego4d`，包含：
  - `ego4d.py`：Ego4D 数据集适配，返回与 DROID 数据集一致的五元组 `(buffer, actions, states, extrinsics, indices)`。
  - `train.py`：复制自 `app/vjepa_droid/train.py`，仅将数据入口 import 指向新的 `init_data`（其余训练逻辑保持一致）。
- 新增训练配置：`configs/train/vitg16/ego4d-256px-8f.yaml`，将 `app` 设置为 `vjepa_ego4d`，替换数据集 CSV 路径，关闭 `use_extrinsics`。
- 不修改编码器与预测器实现；不改调度器与优化器；不改 `app/scaffold.py`（仍按 `app` 名动态导入）。

### 精确插入点（现有代码参考）
- 训练脚本中的数据入口（将在新 app 中仅替换为 Ego4D 版本）：
```31:35:/data3/lg2/human_wm/vjepa2/app/vjepa_droid/train.py
from app.vjepa_droid.droid import init_data
from app.vjepa_droid.transforms import make_transforms
from app.vjepa_droid.utils import init_opt, init_video_model, load_checkpoint, load_pretrained
from src.utils.distributed import init_distributed
from src.utils.logging import AverageMeter, CSVLogger, get_logger, gpu_timer
```
- 模型初始化（保持不变；注意 `action_embed_dim=7`, `use_extrinsics` 将在配置里设为 `false`）：
```191:213:/data3/lg2/human_wm/vjepa2/app/vjepa_droid/train.py
    encoder, predictor = init_video_model(
        uniform_power=uniform_power,
        device=device,
        patch_size=patch_size,
        max_num_frames=512,
        tubelet_size=tubelet_size,
        model_name=model_name,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_num_heads=pred_num_heads,
        pred_embed_dim=pred_embed_dim,
        action_embed_dim=7,
        pred_is_frame_causal=pred_is_frame_causal,
        use_extrinsics=use_extrinsics,
        use_sdpa=use_sdpa,
        use_silu=use_silu,
        use_pred_silu=use_pred_silu,
        wide_silu=wide_silu,
        use_rope=use_rope,
        use_activation_checkpointing=use_activation_checkpointing,
    )
```
- 数据加载（在新 app 中改为 `from app.vjepa_ego4d.ego4d import init_data`，其余参数保持一致）：
```233:251:/data3/lg2/human_wm/vjepa2/app/vjepa_droid/train.py
    (unsupervised_loader, unsupervised_sampler) = init_data(
        data_path=dataset_path,
        batch_size=batch_size,
        frames_per_clip=max_num_frames,
        tubelet_size=1,
        fps=fps,
        camera_views=camera_views,
        camera_frame=camera_frame,
        stereo_view=stereo_view,
        transform=transform,
        collator=video_collator,
        num_workers=num_workers,
        world_size=world_size,
        pin_mem=pin_mem,
        persistent_workers=persistent_workers,
        rank=rank,
    )
```
- 预测器条件 token（无需修改，供理解接口维度之用；`use_extrinsics=false` 时仅拼接 `action/state` 两类条件）：
```136:156:/data3/lg2/human_wm/vjepa2/src/models/ac_predictor.py
    def forward(self, x, actions, states, extrinsics=None):
        # Map tokens to predictor dimensions
        x = self.predictor_embed(x)
        B, N_ctxt, D = x.size()
        T = N_ctxt // (self.grid_height * self.grid_width)

        # Interleave action tokens
        s = self.state_encoder(states).unsqueeze(2)
        a = self.action_encoder(actions).unsqueeze(2)
        x = x.view(B, T, self.grid_height * self.grid_width, D)
        if self.use_extrinsics:
            e = self.extrinsics_encoder(extrinsics).unsqueeze(2)
            x = torch.cat([a, s, e, x], dim=2).flatten(1, 2)
        else:
            x = torch.cat([a, s, x], dim=2).flatten(1, 2)
```

### 新增文件与实现要点
- `app/vjepa_ego4d/ego4d.py`
  - 提供 `init_data(...) -> (DataLoader, DistributedSampler)` 与 `Ego4DVideoACDataset(torch.utils.data.Dataset)`。
  - 读取 CSV（每行一个视频绝对路径）。
  - 使用 Decord 采样一段 clip（与 `src/datasets/video_dataset.py::loadvideo_decord` 一致的采帧策略，或按 `fps`/`frame_step` 固定步长）。
  - 应用 `make_transforms` 后输出 `buffer: [C, T, H, W]`。
  - 生成占位条件：
    - `states`: `torch.zeros(T, 7)`；
    - `actions`: `torch.zeros(T-1, 7)`；
    - `extrinsics`: `torch.zeros(T, 7)`；
    - `indices`: `np.ndarray[int64]` 对应帧索引。

- `app/vjepa_ego4d/train.py`
  - 从 `app/vjepa_droid/train.py` 复制。
  - 仅将 `from app.vjepa_droid.droid import init_data` 改为 `from app.vjepa_ego4d.ego4d import init_data`；`make_transforms` 可直接复用 `app.vjepa.transforms` 或 `app.vjepa_droid.transforms`。
  - 其它训练/损失/优化/分布式/保存逻辑保持不变。

- `configs/train/vitg16/ego4d-256px-8f.yaml`（示例骨架）
```yaml
app: vjepa_ego4d
folder: /your_folder/ego4d/4.8.vitg16-256px-8f

data:
  batch_size: 8
  crop_size: 256
  datasets:
    - /abs/path/ego4d_train_paths.csv  # 每行一个视频绝对路径
  dataset_fpcs:
    - 8
  fps: 4
  num_workers: 12
  patch_size: 16
  pin_mem: true
  stereo_view: false
  tubelet_size: 2

data_aug:
  auto_augment: false
  horizontal_flip: false
  motion_shift: false
  random_resize_aspect_ratio: [0.75, 1.35]
  random_resize_scale: [1.777, 1.777]
  reprob: 0.0

loss:
  auto_steps: 2
  loss_exp: 1.0
  normalize_reps: true

meta:
  dtype: bfloat16
  resume_checkpoint: null
  load_predictor: false
  pretrain_checkpoint: /your_vjepa2_checkpoints/vitg.pt
  context_encoder_key: target_encoder
  target_encoder_key: target_encoder
  save_every_freq: 25
  seed: 239
  use_sdpa: true

model:
  model_name: vit_giant_xformers
  pred_depth: 24
  pred_embed_dim: 1024
  pred_is_frame_causal: true
  pred_num_heads: 16
  uniform_power: true
  use_activation_checkpointing: true
  use_extrinsics: false  # 关闭外参
  use_rope: true

optimization:
  anneal: 15
  epochs: 315
  final_lr: 0.0
  final_weight_decay: 0.04
  ipe: 300
  lr: 0.000425
  start_lr: 0.000075
  warmup: 15
  weight_decay: 0.04
```

### 运行与验证
- 准备 CSV：`/abs/path/ego4d_train_paths.csv`，每行一个 MP4 绝对路径。
- 启动训练（单机示例）：
```bash
python -m app.main \
  --fname /data3/lg2/human_wm/vjepa2/configs/train/vitg16/ego4d-256px-8f.yaml \
  --devices cuda:0
```
- 观测指标：
  - `loss` = `jloss + sloss`；短期稳定性看 `jloss`，长时域滚动看 `sloss`；曲线应稳定下降。

### 风险与后续优化（不在本次最小改动范围内）
- **零条件占位导致条件信息缺失**：模型等价于“无动作条件”的自回归表征预测，可能影响长时域稳定性。
  - 后续可引入“伪动作/状态”（如光流统计、相机自运动估计）替换零向量，保持接口不变即可渐进增强。
- **Ego4D 视频长度差异大**：建议在配置中开启 `filter_short_videos`（如迁移 `src/datasets/video_dataset.py` 的策略）以跳过过短样本。

### 变更清单
- 新增：
  - `app/vjepa_ego4d/ego4d.py`（Ego4D 数据适配，返回五元组）
  - `app/vjepa_ego4d/train.py`（复制 droid 训练脚本，仅替换数据入口）
  - `configs/train/vitg16/ego4d-256px-8f.yaml`（指向 Ego4D CSV，关闭外参）
- 复用：
  - `app/vjepa/transforms.py` 或 `app/vjepa_droid/transforms.py`（视频增强与归一化）
  - `app/vjepa_droid/utils.py`（模型初始化、优化器与调度器）
  - `app/scaffold.py`（按配置中的 `app` 动态加载）
- 不修改：
  - `src/models/ac_predictor.py`、`src/models/vision_transformer.py`、优化器/调度器与分布式工具

### 审核点（双检）
- 形状对齐：
  - `buffer: [C, T, H, W]`；`actions: [T-1, 7]`；`states: [T, 7]`；`extrinsics: [T, 7]`；`batch` 后对应 `[B, ...]`。
  - `use_extrinsics=false` 时，预测器仅拼接 2 个条件 token（action+state），掩码与实现一致。
- 下游影响：训练/日志/保存路径保持不变；仅新增 app 与配置，不影响既有流程。
- 报错兜底：Ego4D 个别坏视频样本需与 DROID 一样在 `__getitem__` 中重采样替补，确保数据管线稳定。

---

## Ego4D KeyStep 预判（Probe-based Action Anticipation）方案

### 目标
- 使用本地 Ego4D/Ego-Exo4D 的 KeyStep 标注（如 `/data3/lg2/human_wm/Ego4d/test/annotations/keystep_train.json` 与 `keystep_val.json`），从动作发生前的一段视频内容，预测下一即将发生的 KeyStep（动作类别）。
- 复用 `vjepa2` 的冻结骨干 + 注意力探针（`evals/action_anticipation_frozen`）训练/评测框架，最小改动扩展数据适配。

### 数据与字段映射
- 输入 JSON 结构（样例来自 val）：
  - `taxonomy`: 任务层级到叶子节点（包含 `unique_id`，为稳定的跨文件标识）。
  - `annotations`: 以 `take_uid` 为键；每个 take 含 `take_name` 与 `segments` 列表；每个 `segment` 含：
    - `start_time`、`end_time`（秒）
    - `step_unique_id`（整数，叶子类目 ID，作为动作类别标签）
    - `step_id`、`step_name`、`is_essential` 等元数据
- 本地视频路径（Ego-Exo4D）：
  - 根目录示例：`/data3/lg2/human_wm/Ego4d/exo_data/takes/`
  - 路径模式：`<root>/<take_name>/frame_aligned_videos/downscaled/448/<camera>.mp4`
  - `camera` 建议优先 `aria01*.mp4`（egocentric），找不到再回退 `cam01*.mp4`（exocentric）。

### 采样策略（动作预判）
- 给定片段 `[start_time, end_time]` 与配置的 `anticipation_time_sec ∈ [a_min, a_max]`，随机采样 `a`，计算锚点时间 `af`：
  - `af = start_time * ap + (1 - ap) * end_time - a`，其中 `ap ∈ [ap_min, ap_max]`（默认近 `start_time`，如 `[0.1, 0.1]`）。
  - 以 `af` 为结束点，向前取 `frames_per_clip` 帧，帧间隔由 `fps` 与视频原始 fps 确定（与现有 EK100 实现一致）。
- 标签取该 `segment.step_unique_id`，使用统一的 `action_classes`（由 train/val 合并构建）。

### 具体改动（最小化）
1) 新增 `evals/action_anticipation_frozen/ego4d_keystep.py`
- `filter_annotations(base_path, train_annotations_path, val_annotations_path, camera_glob)`：
  - 解析 train/val 的 JSON，汇总所有叶子 `step_unique_id` 形成 `action_classes: {unique_id -> class_idx}`；
  - 为每个 take 解析可用视频路径（优先匹配 `camera_glob`，如 `aria01*.mp4`，否则回退 `cam01*.mp4`）；
  - 返回：`actions`、`train=(paths, {take_name: pd.DataFrame(segments)})`、`val=...` 与 `val_actions`（VAL 可见类集合）。
- `make_webvid(...)`：
  - 仿照 EK100 的 `decode_videos_to_clips` 实现，使用 decord 解码并产出样本：
    - `video: [C,T,H,W]`、`action: int`、`anticipation_time: float`。

2) 轻量修改 `evals/action_anticipation_frozen/dataloader.py`
- 在 `filter_annotations` 与 `init_data` 中增加：当 `dataset.lower()` 包含 `ego4d` 或 `keystep` 时，引入上述 `ego4d_keystep` 的函数。
- 其余训练循环与探针模型完全复用。

3) 新增配置文件（示例）
- `configs/eval/vitl/ego4d_keystep.yaml`
```yaml
experiment:
  classifier:
    num_heads: 8
    num_probe_blocks: 2
  data:
    dataset: EGO4D_KEYSTEP
    base_path: /data3/lg2/human_wm/Ego4d/exo_data/takes
    dataset_train: /data3/lg2/human_wm/Ego4d/test/annotations/keystep_train.json
    dataset_val: /data3/lg2/human_wm/Ego4d/test/annotations/keystep_val.json
    camera_glob: aria01*.mp4  # 回退 cam01*.mp4
    frames_per_clip: 64
    frames_per_second: 4
    resolution: 256
    train_anticipation_time_sec: [0.5, 2.0]
    train_anticipation_point: [0.1, 0.1]
    anticipation_time_sec: [0.5, 2.0]
    val_anticipation_point: [0.0, 0.0]
    num_workers: 12
    pin_memory: true
  optimization:
    batch_size: 8
    num_epochs: 20
    use_bfloat16: true
    use_focal_loss: false
    multihead_kwargs:
      - {weight_decay: 0.04, final_weight_decay: 0.04, start_lr: 7.5e-5, lr: 4.25e-4, final_lr: 0.0, warmup: 15}
model_kwargs:
  checkpoint: /your_vjepa2_checkpoints/vitg-384.pt
  module_name: evals.action_anticipation_frozen.modelcustom.vit_encoder_predictor_concat_ar
  pretrain_kwargs:
    encoder: {model_name: vit_giant_xformers, checkpoint_key: target_encoder, num_heads: 16}
    predictor: {model_name: vit_predictor, checkpoint_key: predictor}
  wrapper_kwargs: {num_output_frames: 2, num_steps: 1}
tag: ego4d-keystep-vitl
folder: /your_logs_root/ego4d_keystep/
```

### 运行命令
```bash
python -m evals.main \
  --fname configs/eval/vitl/ego4d_keystep.yaml \
  --devices cuda:0
```

### 验证要点
- 训练/验证日志应输出 `val-acc` 与 `val-recall`（action-only）。
- 随机抽查样本：锚点 `af` 位于标注动作开始前 `a` 秒，采样窗口不跨越动作起点；过短片段自动跳过或重采样。

### 风险与对策
- 相机文件命名差异：通过 `camera_glob` + 回退策略匹配；若多视角需要混采，可扩展为多候选视角随机采样。
- 类别不平衡：可允许 focal loss（配置开关）。
- 超长/超短片段：设定 `frames_per_clip` 与 `fps` 保守值；不足时回退至首帧填充或跳过。
- 稀有类在 VAL 不出现：通过 `valid_actions` 规避对未出现类别计分。