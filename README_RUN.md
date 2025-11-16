# V-JEPA2 + Ego4D 运行指南

本文档提供两套方案的快速运行说明：
- **方案A**：Ego4D 上的 AC 训练（世界模型自监督，`app` 路径）
- **方案B**：KeyStep 探针式动作预判（冻结骨干 + 轻量探针，`eval` 路径）

---

## 共同前置

### 环境安装
```bash
cd /data3/lg2/human_wm/vjepa2
conda create -n vjepa2-312 python=3.12 -y
conda activate vjepa2-312
pip install .  # 或 pip install -e . 用于开发模式
```

### 依赖要求
- PyTorch（含 CUDA 支持）
- decord（视频解码库）
- 其他依赖会在 `pip install .` 时自动安装

---

## 快速排查流程

> 适用于长时间训练前的“一次性体检”，可快速暴露环境、分布式、数据与热图常见问题。

1. **环境与依赖自检**  
   ```bash
   cd /data3/lg2/human_wm/V-jepa2-heatmap
   python tools/env_sanity.py
   ```  
   输出会列出 CUDA、cuDNN、NCCL 环境变量以及 `wandb`/`decord` 等依赖的可用性。

2. **数据 + 热图体检**  
   ```bash
   python tools/heatmap_sanity_check.py \
     --config configs/eval/vitg-384/ek100-heatmap.yaml \
     --split train \
     --max-samples 64
   ```  
   默认随机抽样 64 个片段，逐条检查热图是否缺失、尺寸是否匹配（含 NaN/Inf 统计）。`--split val` 可检查验证集。

3. **分布式/多卡预热**  
   ```bash
   torchrun --nproc_per_node=4 tools/distributed_sanity_step.py \
     --config configs/eval/vitg-384/ek100-heatmap.yaml \
     --dtype bf16
   ```  
   仅执行一次前向 + `all_reduce`，可以迅速验证 NCCL 初始化、BF16 amp 以及模型权重加载。

4. **开启调试模式跑评估**  
   在评估配置中启用 `experiment.debug`：  
   ```yaml
   experiment:
     debug:
       enable: true
       max_train_samples: 32
       max_val_samples: 16
       batch_size: 1
       num_epochs: 1
       disable_wandb: true
   ```  
   再运行 `python -m evals.main ...` 时会自动截断样本数、关闭 W&B 并仅训练 1 轮，几分钟即可验证整条流水线是否畅通。排查结束后记得将 `enable` 设回 `false`。

---

## 方案A：Ego4D 上的 AC 训练（世界模型自监督）

### 目标
用 Ego4D 原始视频替换 DROID 数据集，训练/微调 V-JEPA2 的 encoder + AC predictor。  
不进行分类任务，优化 jepa loss (jloss) + smooth loss (sloss)，学习视频的时空表征。

### 数据准备
1. 准备一个 CSV 文件，每行包含一个 Ego4D MP4 视频的**绝对路径**
2. 示例格式：
   ```
   /data3/lg2/human_wm/Ego4d/exo_data/takes/cmu_bike01_2/frame_aligned_videos/downscaled/448/aria01_211-1.mp4
   /data3/lg2/human_wm/Ego4d/exo_data/takes/cmu_bike02_1/frame_aligned_videos/downscaled/448/aria01_214-1.mp4
   ```

### 配置文件
编辑 `configs/train/vitg16/ego4d-256px-8f.yaml`：

```yaml
data:
  datasets:
    - /abs/path/to/your/ego4d_train_paths.csv  # 修改为你的 CSV 路径

meta:
  pretrain_checkpoint: /path/to/vjepa2_pretrained.pt  # V-JEPA2 预训练权重

folder: /path/to/output/checkpoints  # 训练日志与 checkpoint 输出目录

model:
  use_extrinsics: false  # 保持此设置（Ego4D 无机器人外参）
```

### 运行训练
```bash
python -m app.main \
  --fname configs/train/vitg16/ego4d-256px-8f.yaml \
  --devices cuda:0
```

### 快速验证（Sanity Check）
在配置文件中临时修改：
- `optimization.num_epochs: 1`
- `data.batch_size: 2`（降低批大小）

训练完成后，checkpoint 会保存在 `folder/latest.pt`。

---

## 方案B：KeyStep 探针式动作预判（冻结骨干 + 轻量探针）

### 目标
从"动作发生前"的视频片段预测即将发生的 KeyStep 类别。  
仅训练轻量级注意力探针（attentive probe），V-JEPA2 骨干保持冻结。

### 数据准备
1. **takes 根目录**：`/data3/lg2/human_wm/Ego4d/exo_data/takes`
2. **标注 JSON**：
   - 训练集：`/data3/lg2/human_wm/Ego4d/test/annotations/keystep_train.json`
   - 验证集：`/data3/lg2/human_wm/Ego4d/test/annotations/keystep_val.json`
3. 视频文件应位于：`<base_path>/<take_name>/frame_aligned_videos/downscaled/448/`

### 配置文件
编辑 `configs/eval/vitl/ego4d_keystep.yaml`：

```yaml
experiment:
  data:
    dataset: EGO4D_KEYSTEP
    base_path: /data3/lg2/human_wm/Ego4d/exo_data/takes
    dataset_train: /data3/lg2/human_wm/Ego4d/test/annotations/keystep_train.json
    dataset_val: /data3/lg2/human_wm/Ego4d/test/annotations/keystep_val.json
    camera_glob: aria01*.mp4  # 如无 aria 相机，改为 cam01*.mp4
    frames_per_clip: 16
    frames_per_second: 4
    resolution: 224

model_kwargs:
  checkpoint: /path/to/vitg-384.pt  # V-JEPA2 预训练权重
  module_name: evals.action_anticipation_frozen.modelcustom.vit_encoder_predictor_concat_ar

folder: /path/to/output  # 输出目录
```

### 运行训练（含验证）
```bash
python -m evals.main \
  --fname configs/eval/vitl/ego4d_keystep.yaml \
  --devices cuda:0
```

### 仅做推理验证（Val-only）
1. 在配置文件顶层添加：
   ```yaml
   val_only: true
   resume_checkpoint: /path/to/folder/ego4d-keystep-vitl/latest.pt
   ```
2. 运行：
   ```bash
   python -m evals.main \
     --fname configs/eval/vitl/ego4d_keystep.yaml \
     --devices cuda:0
   ```

### 快速验证（Sanity Check）
在配置文件中临时修改：
- `optimization.num_epochs: 1`
- `optimization.batch_size: 2`
- `experiment.data.frames_per_clip: 8`（减少帧数）
- `experiment.data.resolution: 112`（降低分辨率）

观察日志中的 `val-acc` 与 `val-recall` 指标。

---
