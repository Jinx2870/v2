### 目标与范围（Clarify Scope First）

- 目标：将 `VisionTransformerPredictorAC` 的条件输入由“动作/状态（及可选外参）”切换为“每帧 gaze heatmap（来自 `gazelle/results/.../gaze.npy`，形状 \(T, 64, 64\)）”。要求在不破坏现有训练与推理流程的前提下，实现可配置的条件类型切换。
- 范围：不仅修改 `vjepa2/src/models/ac_predictor.py`，还需更新构建与调用 AC predictor 的 APP 侧（`app/`）、配置（`configs/`）以及数据加载（dataset/collator）使之能够读取并对齐 heatmap，并在前向时传入 predictor。默认保持向后兼容（默认仍为原 action 条件）。

---

### 现状梳理

- AC Predictor 构造与前向：
  - 模型定义：`vjepa2/src/models/ac_predictor.py`（已有动作/状态/外参三类条件 token 拼接，注意力掩码通过 `build_action_block_causal_attention_mask` 支持任意 `add_tokens`）
  - 注意力模块与掩码：`vjepa2/src/models/utils/modules.py` 的 `ACRoPEAttention.forward(..., action_tokens=K)` 能处理任意 `K` 个条件 token
- AC Predictor 使用入口（实例化/调用）：
  - Hub 构建：`vjepa2/src/hub/backbones.py` 中 `vjepa2_ac_vit_giant -> _make_vjepa2_ac_model(...)` 通过 `vit_ac_predictor.vit_ac_predictor(**kwargs)` 创建 predictor
  - DROID 训练管线（使用 AC predictor）：`vjepa2/app/vjepa_droid/utils.py:init_video_model` 实例化 AC predictor；`vjepa2/app/vjepa_droid/train.py` 在训练时前向调用 `predictor(z, actions, states, extrinsics)`
- 通用视频数据集：`vjepa2/src/datasets/video_dataset.py` 读取视频并返回 `(buffer, label, clip_indices)`。`MaskCollator` 负责生成 mask 并作为 collate_fn 使用。
- Gaze heatmap 数据源（示例）：
  - 根目录：`/data3/lg2/human_wm/gazelle/results/<seq_id>/`
  - 文件：`gaze.npy`（\(T,64,64\)）、`meta.json`（包含 `input_video`, `fps`, `total_frames` 等）、`gaze_coords.npy`、`heatmap_shape.txt`

---

### 方案总览（Minimal, Contained Changes）

在不重构现有框架的前提下，仅增加“heatmap 条件”分支和必要的入参，保证：
- 可配置切换：`condition_type ∈ {"action","gaze_heatmap"}`（默认 "action"）
- 每帧 1 个 heatmap 条件 token，维持与现有注意力/掩码逻辑一致
- APP 与配置侧仅做极少数、显式、可回退的变更
- 数据加载仅在需要时读取并对齐 heatmap，产出 `batch["heatmaps"]` 或等价张量

---

### 精确插入点与改动说明（Locate Exact Code Insertion Point）

1) 模型：`vjepa2/src/models/ac_predictor.py`
- 构造函数新增参数（不破坏现有调用）：
  - `condition_type: Literal["action","gaze_heatmap"] = "action"`
  - `heatmap_size: Tuple[int,int] = (64,64)`
  - 内部属性：
    - `self.cond_tokens = 1 if condition_type=="gaze_heatmap" else (3 if use_extrinsics else 2)`
    - 若 `condition_type=="gaze_heatmap"`：新增 `self.heatmap_encoder = nn.Linear(heatmap_size[0]*heatmap_size[1], predictor_embed_dim, bias=True)`
- 注意力掩码处（原先基于 `use_extrinsics` 写死 2/3）：
  - 将 `add_tokens=...` 修改为 `add_tokens=self.cond_tokens`
- `forward` 签名与分支：
  - 改为：`def forward(self, x, actions=None, states=None, extrinsics=None, heatmaps=None):`
  - 当 `self.condition_type=="gaze_heatmap"`：
    - 断言 `heatmaps` 非空，形状 `[B, T, Hm, Wm]`，其中 `Hm, Wm == heatmap_size`
    - `h = self.heatmap_encoder(heatmaps.view(B, T, -1)).unsqueeze(2)` 得 `[B, T, 1, D]`
    - 将 `x.view(B, T, H*W, D)` 后拼接为 `torch.cat([h, x_reshaped], dim=2)`，每帧 1 个 cond token
  - 否则维持原 action/state/(extrinsics) 路径
  - 统一使用 `cond_tokens = self.cond_tokens` 传入下游 attention

建议编辑位置（参考现有行号，可能随增删有微调）：
- 初始化 encoders 附近（约 52-57 行）：新增 `self.heatmap_encoder` 与 `self.condition_type/self.cond_tokens`
- 掩码构造处（约 109-117 行）：`add_tokens=self.cond_tokens`
- forward 中条件 token 拼接（约 146-154 行）：按 `condition_type` 分支替换/插入
- `cond_tokens` 计算（约 155-181 行）：替换为 `self.cond_tokens`

2) Hub 构建：`vjepa2/src/hub/backbones.py`
- `_make_vjepa2_ac_model(...)` 中 `vit_predictor_kwargs.update(**kwargs)` 保持；新增在上层传入：
  - `condition_type="gaze_heatmap"`（当需要）
  - `heatmap_size=(64,64)`
- 无需其它变更（最小侵入）

3) DROID 模型构建：`vjepa2/app/vjepa_droid/utils.py`
- `init_video_model(...)` 构建 AC predictor 时，透传新增参数：
  - `condition_type`、`heatmap_size`
- 默认不改变行为（`condition_type="action"`）。当切换到 `"gaze_heatmap"` 时，动作/状态/外参维度参数仍可保留但不会被使用。

4) DROID 训练前向：`vjepa2/app/vjepa_droid/train.py`
- 获取样本 `sample` 后，当前 `load_clips()` 返回 `(clips, actions, states, extrinsics)`。在切换到 `"gaze_heatmap"` 时：
  - 数据加载（见下节）需让 `sample` 同时返回 `heatmaps`（形状 `[B,T,64,64]`）或在 `load_clips()` 内部根据 `indices` 拉取
  - 前向调用替换为：`_z = predictor(_z, heatmaps=heatmaps)`（保持关键字参数，避免位置参数冲突）
  - 其余滚动/损失逻辑不变，仅修改 predictor 的输入

5) 通用视频数据管线（仅当在 `app/vjepa` 线路中也需要 AC predictor 时）
- 该分支默认使用非 AC predictor，无需改动。如果未来在 `vjepa` 也切到 AC predictor，可复用与 DROID 相同的接入方式：在 collator 或 dataset 返回 heatmaps，并在调用时传 `heatmaps=...`。

---

### 数据接入与对齐（heatmap → batch）

数据源示例：`/data3/lg2/human_wm/gazelle/results/cmu_bike01_2_cam04/gaze.npy`，`meta.json` 包含 `input_video`、`fps`、`total_frames` 等。

推荐两种对接方式（择一实施，均为最小变更）：

- 方案 A（更稳妥）：在训练用的 CSV 中，显式提供 video 与 heatmap 的对应关系  
  CSV 两列：`<video_path> <heatmap_dir>`，其中 `heatmap_dir` 指向 `.../gazelle/results/<seq_id>/`（包含 `gaze.npy`）。  
  - 对 `vjepa2/app/vjepa_droid/droid.py:DROIDVideoDataset.__getitem__`：
    - 解析每行的第二列 `heatmap_dir`，读取 `gaze.npy -> (T_full,64,64)`
    - 根据采样得到的 `indices` 选择同一时间窗的帧，并按 `frameskip` 对齐到 `[T,64,64]`
    - 将 `heatmaps` 一并返回：`return buffer, actions, states, extrinsics, indices, heatmaps`
  - `train.py` 中 `load_clips()` 衔接：从 `sample` 读取 `heatmaps` 并 `.to(device)`，最后调用 `predictor(..., heatmaps=...)`

- 方案 B（零额外标注）：利用 `meta.json["input_video"]` 逆推出 heatmap 目录  
  - 基于 `input_video` 的 stem（如 `.../cam04.mp4` → `cam04`）或更稳妥地基于路径片段（如 `cmu_bike01_2_cam04`）生成 `results/<seq_id>/` 目录，再读 `gaze.npy`
  - 仍按 `indices` 与 `frameskip` 对齐到 `[T,64,64]`
  - 风险：不同数据源命名不一时会失败，因此更推荐方案 A

对齐与规范：
- 形状与 dtype：`heatmaps` 为 `float32`，形状 `[B,T,64,64]`，`T` 必须与编码器输入帧数一致（`tokens_per_frame = H_patches*W_patches` 的 \(T\)）
- 归一化（可选，建议在数据层做，而非模型内部）：
  - 每帧按 `sum` 或 `max` 归一：`heatmap = heatmap / (heatmap.sum()+eps)` 或 `heatmap = heatmap / (heatmap.max()+eps)`
  - 与数据增强（裁剪、翻转）一致处理：若视频做了空间裁剪/翻转，heatmap 应在相同坐标系下同步变换（若 gazelle 已在原分辨率出热图，这一步需谨慎，默认先不做空间增强到 heatmap）

---

### 配置变更（app/config）

以 DROID 训练配置为例（YAML 片段）：

```yaml
model:
  model_name: vit_giant_xformers
  pred_depth: 24
  pred_embed_dim: 1024
  pred_num_heads: 16
  use_rope: true
  use_silu: false
  use_pred_silu: false
  wide_silu: true
  pred_is_frame_causal: true
  use_extrinsics: false
  # 新增
  condition_type: gaze_heatmap        # 默认 action；设为 gaze_heatmap 启用热图条件
  heatmap_size: [64, 64]

data:
  datasets: [</path/to/train_list.csv>]  # 推荐方案 A：每行 <video_path> <heatmap_dir>
  dataset_fpcs: [64]                     # 每 clip 帧数
  fps: 30
  crop_size: 256
  patch_size: 16
  tubelet_size: 2
  batch_size: 8
  num_workers: 8
  persistent_workers: true

# 可选：若使用方案 B（通过 meta.json 反推），则 data 段新增：
heatmap:
  root: /data3/lg2/human_wm/gazelle/results
  # 可选 path 模板/策略；实际在 dataset 内实现
```

在入口 `vjepa2/app/vjepa_droid/utils.py:init_video_model` 处，从 `args["model"]` 读取并透传：
- `condition_type`, `heatmap_size`

在 `vjepa2/app/vjepa_droid/train.py` 中：
- `load_clips()` 增补对 `heatmaps` 的搬运：`heatmaps = sample[4].to(device, non_blocking=True)`（或根据返回项次序调整）
- `forward_predictions()` 内部 `_step_predictor` 改为接收 `heatmaps` 并传入 `predictor(_z, heatmaps=heatmaps)`；其余不变

---

### 边界与验证（Double Check Everything）

- 注意力掩码/相对位置：`build_action_block_causal_attention_mask` 与 `ACRoPEAttention.forward(..., action_tokens=K)` 已对任意 `K` 兼容，从 2/3 切到 1 个 heatmap token 安全
- 性能与参数量：新增 `Linear(4096 → predictor_embed_dim)`，以默认 1024 维为例，约 4.2M 参数；可接受
- 兼容性：默认 `condition_type="action"` 保持原行为；仅当切到 `"gaze_heatmap"` 时启用热图路径
- 时间对齐：务必与视频采样的 `indices`、`frameskip/tubelet` 一致，否则会出现帧错位
- 空间增强：若对视频做裁剪/翻转，是否需要同步到 heatmap 取决于 gazelle 的热图坐标定义；默认先不做，以免引入失真

建议最小验证：
- 单 batch 前向，打印张量形状与设备（或断言）确认 `[B,T,64,64]`、`T` 与编码器一致
- 开启/关闭 `condition_type` 在相同数据上跑 1-2 step，确保无形状/类型/设备错误

---

### 文件改动清单与作用（Deliver Clearly）

- `vjepa2/src/models/ac_predictor.py`
  - 新增：`condition_type`、`heatmap_size`、`self.heatmap_encoder`、`self.cond_tokens`
  - 修改：掩码 `add_tokens=self.cond_tokens`
  - 修改：`forward(..., heatmaps=None)` 与 heatmap 分支；统一 `cond_tokens=self.cond_tokens`
- `vjepa2/src/hub/backbones.py`
  - 透传：从上层 `kwargs` 将 `condition_type`、`heatmap_size` 传入 `vit_ac_predictor`
- `vjepa2/app/vjepa_droid/utils.py`
  - 透传：`init_video_model(...)` 构建 AC predictor 时传 `condition_type`、`heatmap_size`
- `vjepa2/app/vjepa_droid/droid.py`
  - 读取：基于 CSV 第二列（方案 A）或 `meta.json`（方案 B）加载 `gaze.npy`
  - 对齐：按 `indices`、`frameskip` 切片到 `[T,64,64]` 并返回
- `vjepa2/app/vjepa_droid/train.py`
  - 搬运：`heatmaps = ... .to(device)`；前向：`predictor(_z, heatmaps=heatmaps)`
- `vjepa2/configs/.../*.yaml`
  - 新增字段：`model.condition_type`、`model.heatmap_size`；（方案 A）数据 CSV 第二列提供 heatmap 目录

---

### 风险与假设

- 假设所有 heatmap 为 `64x64`；如有偏差，在数据层 resize 到配置的 `heatmap_size`
- 假设数据 CSV/`meta.json` 可稳定映射 `video -> gaze.npy`；否则需提供显式映射文件
- 若未来需多帧多 token（例如把 heatmap 的局部块作为多 token），需要同步调整 `self.cond_tokens` 与拼接顺序；当前方案固定每帧 1 token 以保持最小改动与稳定性

---

### 验收标准

- 在 `condition_type="gaze_heatmap"` 下能跑通 DROID 训练 1-2 个 iteration，无 shape/device 错误
- 切回 `"action"` 行为无回归
- 配置切换仅需修改 YAML 中的 1-2 个字段，APP 侧无需再写额外代码

---

### 附：示例 CSV（方案 A）

```text
/abs/path/to/video1.mp4 /data3/lg2/human_wm/gazelle/results/cmu_bike01_2_cam04
/abs/path/to/video2.mp4 /data3/lg2/human_wm/gazelle/results/cmu_bike03_2_cam02
```

在 `droid.py:__getitem__` 中：
- 使用第二列目录拼接 `gaze.npy`，加载为 `np.float32`
- 根据 `indices` 与 `frameskip` 切片并返回 `heatmaps`


