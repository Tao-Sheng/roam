# SAN ONNX fast CPU 实机测试与复现

**日期**：2026-12-03
**测试机**：AMD Ryzen 7 7840HS，8C/16T，27 GB RAM，无 CUDA
**测试对象**：SAN ViT-B/16，`san_vit_b_16.pth`
**数据**：ROAM `examples/elevation_mapping/data/seealpsee_trail`，96 帧
**指标参照**：仓库记录的 SAN 语义层 `clip.npz:sem`，**不是 GT**

> 这是本机 CPU 实机测试，不是 quadruped 机器人上的闭环测试。

## 1. 结论

| 配置 | 单帧 | 峰值 RSS | 说明 |
|---|---:|---:|---|
| PyTorch 精度优先（side 1.0 / clip 0.5） | 1.62 s | 2.5–2.8 GB | 保 recorded SAN 一致性 |
| **ONNX fast（side 0.5 / clip 0.5）** | **0.264 s** | **1.61 GB** | 固定 9 类图 |
| ONNX dynamic（side 0.5 / clip 0.5） | 0.3–0.45 s | 1.46 GB（热缓存） | 运行时词表；首次新词表约 7 s |

固定 9 类 ONNX 相对精度优先版约 **6.1x** 加速，内存降低约 1 GB。

## 2. 固定 9 类 ONNX 结果

96 帧、单线程池 8 线程：

| 项 | 值 |
|---|---:|
| total | **0.264 s/帧** |
| forward | 0.249 s |
| preprocess | 0.002 s |
| postprocess | 0.012 s |
| 模型加载 | 0.71 s |
| 峰值 RSS | **1609 MB** |
| ONNX 文件 | 361 MB |

与 recorded SAN 的一致性：

| 通道 | MAE | RMSE | corr |
|---|---:|---:|---:|
| risk | 0.0516 | 0.0762 | 0.9670 |
| steppable | 0.0839 | 0.1273 | 0.9213 |
| preferred_area | 0.0686 | 0.1067 | 0.9832 |

精度优先 PyTorch 对照：

| 通道 | MAE | RMSE | corr |
|---|---:|---:|---:|
| risk | 0.0399 | 0.0567 | 0.9839 |
| steppable | 0.0664 | 0.1011 | 0.9465 |
| preferred_area | 0.0708 | 0.1014 | 0.9896 |

ONNX fast 的 risk/steppable 有 15–30% MAE 退化，preferred_area 略好；这是速度换精度，不是无损加速。

## 3. 动态词表后端

`SAN_ONNX` 支持 VLM 运行时标签，不需要为每组标签重新导出图：

- 冷启动：加载 text tower + 编码 14 模板，约 6.7–7.5 s；
- 热启动：词表权重缓存在 `.cache_san/vocab/`，约 0.85–1.1 s 初始化、0.3–0.45 s/帧；
- 峰值 RSS：冷启动约 2.03 GB，热缓存约 **1.46 GB**；
- 与固定 9 类 ONNX 层差异：MAE 1.2e-4，max 5.6e-3；
- 删除 `buildings` 后输出 8 类正常。

接入：

```python
from vlm_nav.vlm_seg.semantic_label_processor import (
    SemanticLabelProcessor, SegmentationParameters,
)

cfg = SegmentationParameters(segmentation_model="SAN_ONNX")
processor = SemanticLabelProcessor(cfg)
```

或：

```python
VLMNavAgent(..., segmentation_model="SAN_ONNX")
```

## 4. 端到端 CLI 验证

`example.py`，8 类徒步场景，热词表缓存，含 matplotlib 保存图片：

```text
2.76 s wall，1.26 GB 峰值 RSS
```

命令：

```bash
cd /home/nical/Personal/new_journey/roam

MPLBACKEND=Agg \
PYTHONPATH=vlm_nav:.deps_san:/home/nical/Personal/new_journey/SAN \
python3 vlm_nav/example.py vlm_nav/example_data/hiking_lake.jpg \
  -c vlm_nav/config/prompts.yaml -s SAN_ONNX \
  -l docs/deepseek_vlm_samples/hiking_lake_labels.json
```

## 5. 环境

| 项 | 值 |
|---|---|
| CPU | AMD Ryzen 7 7840HS，8C/16T |
| PyTorch | 1.12.1+cu102，CPU |
| detectron2 | 0.6，CPU 编译 |
| OpenCLIP | 2.16.0 |
| timm | 0.6.12 |
| ONNX Runtime | 1.23.2 |
| onnx（仅导出） | 1.14.1 |
| SAN 权重 | 699 MB，SHA256 `d616d...f19da` |

## 6. 复现

### 6.1 准备权重和 ONNX

```bash
cd /home/nical/Personal/new_journey/roam
./vlm_nav/prepare_san_cpu.sh
```

如果 `.deps_san` / `.deps_onnx` 尚未安装，脚本会给出安装提示。需要：

```bash
python3 -m pip install --target .deps_onnx --no-deps 'onnx==1.14.1'
```

### 6.2 完整 96 帧

```bash
./vlm_nav/reproduce_san_cpu_onnx.sh
```

输出：

- `docs/results/san_cpu_onnx/summary.json`
- `docs/results/san_cpu_onnx/frame_0048.png`

### 6.3 动态词表图

```bash
PYTHONPATH=.deps_onnx:.deps_san:/home/nical/Personal/new_journey/SAN \
python3 vlm_nav/export_san_onnx.py \
  --config /home/nical/Personal/new_journey/SAN/configs/san_clip_vit_res4_coco.yaml \
  --weights .cache_san/san_vit_b_16.pth \
  --side-scale 0.5 --clip-scale 0.5 \
  --input-height 320 --input-width 480 \
  --output-height 320 --output-width 480 \
  --dynamic-vocab \
  --out .cache_san/san_dynamic_side05_320.onnx
```

## 7. 为什么不在仓库里提交权重/ONNX

- SAN 权重 699 MB，固定 ONNX 361 MB，动态 ONNX 361 MB；
- GitHub 普通文件上限 100 MB，不能直接 `git add`；
- Git LFS 免费额度 1 GB，两个 ONNX 加权重已超过 1 GB；
- 权重来自 SAN/HuggingFace，应保留原始来源和 SHA，而不是复制进仓库；
- ONNX 可以由权重 **约 8 s 重新导出**，没必要作为源码提交。

因此仓库只提交配置、脚本、SHA 和测试结果；权重/ONNX 用 `prepare_san_cpu.sh` 获取/生成。

## 8. 限制

- recorded SAN 是模型输出，不是 GT；
- 只测 Seealpsee 一个 clip，本机 CPU，不是机器人闭环；
- 固定图固定 9 类；动态图固定 320x480 输入；
- ONNX fast 不是精度优先版；安全关键场景应先用 0.75 倍 side 或 PyTorch 精度优先；
- 换相机/场景需要重新验证。
