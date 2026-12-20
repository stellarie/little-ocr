<div align="center">

# ♡ little-ocr ♡

**无需 PyTorch、可在 CPU 上运行的轻量级三值化泛中日韩字符识别器~**

[English](README.md) | 简体中文 | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## 这是什么？

`little-ocr` 是一款面向泛中日韩汉字、假名、字母数字与古籍字体的紧凑型单字 OCR 引擎。

- **主干网络（`.locr`）**：三值化视觉编码器（`32x32` 灰度输入 -> `6x6` 步幅 4 填充 1 重叠分块 -> 4 层 RMSNorm/Attention/SwiGLU 且末层仅保留 CLS -> 128 维 L2 CosFace 向量），提供 `nano`、`nano_wide` 与 `base` 三种宽度配置。
- **模块化原型包（`.q8pack`）**：解耦的 `q8` 余弦原型表（`136 B/prototype`），可按需切分为独立原型包（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`），支持单独加载、组合加载或免重新训练追加零样本字符。

在 Python 中加载一个 `.locr` 主干与一个或多个 `.q8pack` 文件，即可在 CPU 上以毫秒级延迟获取 top-k 字符预测。

### 模型架构

| 架构 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` 体积 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` |
| `base` | `256` | `8` | `512` | `128` | — |

## 实测数据 (´ ˘ `)

以下数据全部来自 `StandaloneRecogniser` 配合 `little_gemm.dll` 在 CPU 上的实测结果。`predict_topk` 快速路径（`np.argpartition`、预缓存 `ws_u16` 与向量化 `as_strided` 分块）将 10,000 原型的 CPU 延迟从 `11.80 ms` 降至 **`2.72 ms/char` p50**（`2.85 ms` p95），提速 **4.33×**。

### `nano_wide` 泛中日韩与课程学习实测

训练使用 41 种 CJK 字体（含 Noto Sans/Serif SC & TC、BIZ UDMincho、Shippori Mincho 与行书/草书）、8 组高混淆字对，以及半透明 VN 对话框与 14–18 px 低分辨率/JPEG 增强（`render.py`）。

| 运行配置 | 类别数与范围 | Top-1（fp32 / q8） | CPU p50（`little_gemm`） | 常驻内存 | 磁盘占用 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `v2_nano_wide_3200` | 3,200 类（33 种 CJK 字体含明朝/行书 + 14–18 px 低分辨率/JPEG） | `96.56%` / `96.06%`（`0.185` q8 loss） | `4.79 ms` | `1.52 MiB` | `1.31 MiB` |
| `v2_nano_wide_10k_playbook` | 10,000 泛中日韩类别（41 种 CJK 字体 + 8 组高混淆字对 + VN 对话框增强） | `96.49%`（`0.306` loss） / `94.58%`（`96.35%` JP 3.2k 核心） | `2.72 ms`（`2.85 ms` p95） | `2.42 MiB`（`jp_core` 为 `1.51 MiB`） | `2.71 MiB` |
| `v2_nano_wide_10k_alphanum` | 10,195 类（含 +195 ASCII/全角字母数字与 CJK 标点） | `94.79%` / `89.65%` | `10.31 ms` | `2.45 MiB` | — |

### 多类别与真实 VN 端到端评测（`v2_nano_wide_10k_playbook`）

| 评测项 | 范围与裁切方式 | 实测结果 |
| :--- | :--- | :--- |
| 416 张多类别总计 | 行相对 26/32 em-box 裁切 | `95.06%` |
| `kanken` | 印刷汉字子集 | `99.04%` |
| `articles_graded` / `zh_sc_tc` | 分级文章与简繁中文文本 | `96.76%` / `95.47%` |
| `orientations` | 横排与竖排文本 | `96.60%` |
| `vn_scenes` / HD | 视觉小说场景（全部 / 高清） | `91.52%` / `98.18%` |
| 真实 VN 端到端（`little-det` + `little-ocr` 10k） | 51 张日/中 Steam VN 截图，有界扩展 | `99.8 ms` 均值/对话框（`31.1 ms` `det` + `68.6 ms` `rec`） |

### `nano` 基线与零样本实测（`runs/v2_nano_3200`）

| 指标 | 实测值 |
| :--- | :--- |
| 磁盘占用（3,200 类） | `925.8 KB`（`235.5 KB` `.locr` + `690.3 KB` `.q8pack`） |
| 常驻内存（3,200 类） | `0.99 MB` |
| CPU p50 延迟（`little_gemm`） | `3.95 ms`–`5.21 ms` |
| 4 种未见现代 CJK 字体 Top-1 | `81.04%` |
| 未见 `glyph-atlas-kanji` 古籍书籍 Top-1 | `51.56%` |
| `kmnist` 测试集 Top-1（`q8` 精度损失 `<= 0.01pp`） | `73.29%` |
| 1,000 个零样本未见 CJK 原型（Top-1 / Top-5） | `51.00%` / `63.70%` |
| 10,000 原型实时 CPU p50 延迟 | `10.03 ms`（`1.90 MB` 常驻内存） |

## 环境要求

- Python `>= 3.11`
- `numpy`、`pillow >= 13`、`fonttools`、`pyarrow`
- 可选：`little_gemm.dll` 原生 C 加速库（缺失时自动回退至分块 NumPy）
- 可选：`torch`（仅训练与 QAT 导出需要，推理无需安装）

## 安装

### 1. 安装包

```bash
pip install -e .
```

Pip 会以可编辑模式安装 `little-ocr` 及其核心运行时依赖。

### 2. 运行测试套件

```bash
python -m pytest tests/ -v
```

Pytest 会运行 v2 数据、模型、导出及独立运行时测试并输出全部通过的结果。

## API

`little_ocr.v2.runtime.StandaloneRecogniser` 零 PyTorch 依赖运行推理，支持可选 `little_gemm.dll` FFI 与有界 LRU 切片缓存。

| 方法 | 功能说明 |
| :--- | :--- |
| `encode(cell_u8, *, bypass_cache=False)` | 将 `32x32` `uint8` 灰度切片编码为 128 维 L2 归一化 `float32` 向量。 |
| `predict_topk(cell_u8, top_k=5, *, bypass_cache=False)` | 对所有已加载的 `.q8pack` 原型打分，按最大值聚合返回 top-k 字符。 |
| `memory_footprint_bytes()` | 返回主干权重、原型表与临时缓冲区的常驻内存字节明细。 |
| `benchmark(iters=100, warmup=10)` | 在合成切片上测量 CPU p50/p95 毫秒级延迟。 |
| `clear_cache()` | 清空有界 LRU 向量缓存与 top-k 预测缓存。 |

### 调用示例

```python
import numpy as np
from little_ocr.v2.runtime import StandaloneRecogniser

rec = StandaloneRecogniser(
    locr_path="runs/v2_nano_wide_10k_playbook/little_ocr_v2_nano_wide.locr",
    q8pack_paths=[
        "runs/v2_nano_wide_10k_playbook/packs/jp_core.q8pack",
        "runs/v2_nano_wide_10k_playbook/packs/zh_sc.q8pack",
    ],
)

cell = np.zeros((32, 32), dtype=np.uint8)
hits = rec.predict_topk(cell, top_k=5)
print(hits[0])
```

## 配置

| 参数 | 位置 | 默认值 |
| :--- | :--- | :--- |
| `cache_size` | `StandaloneRecogniser.__init__` | `256` |
| `use_little_gemm` | `StandaloneRecogniser.__init__` | `True` |
| `q8_chunk_size` | `StandaloneRecogniser.__init__` | `1024` |
| `--arch` | `train_full.py`（`nano`、`nano_wide`、`base`） | `nano` |
| `--qat-distill` / `--no-qat-distill` | `train_full.py` / `curriculum.py` | `False` |
| `--modular-packs` / `--no-modular-packs` | `train_full.py` / `curriculum.py` | `False` |
| `--kuzushiji-parquet-dir` | `train_full.py` / `curriculum.py` | `None` |
| `--include-punct-alphanum` / `--no-include-punct-alphanum` | `curriculum.py` | `False` |
| `--freeze-t2-frac` | `curriculum.py` | `0.15` |
| `--jepa-lambda` | `train_full.py` / `curriculum.py` / `shootout.py` | `0.0` |
| `--jepa-mask-ratio` | `train_full.py` / `curriculum.py` / `shootout.py` | `0.25` |
| `--jepa-cross-view` / `--no-jepa-cross-view` | `train_full.py` / `curriculum.py` / `shootout.py` | `True` |

## 开发 (｀ω´)ゞ

运行完整测试套件：

```bash
python -m pytest tests/ -v
```

使用 QAT 蒸馏训练并导出 `nano_wide` 3,200 类主干网络：

```bash
python -m little_ocr.v2.train_full --arch nano_wide --classes 3200 --qat-distill --out-dir runs/v2_nano_wide_3200
```

通过课程学习将 3,200 类模型扩展至 10,000 泛中日韩类别，并导出模块化 `.q8pack`：

```bash
python -m little_ocr.v2.curriculum --base-dir runs/v2_nano_wide_3200 --target-classes 10000 --qat-distill --modular-packs --out-dir runs/v2_nano_wide_10k_playbook
```

从已有运行目录导出可选模块化 `.q8pack` 切片（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）：

```bash
python -m little_ocr.v2.export --run-dir runs/v2_nano_wide_10k_playbook
```

启用可选的 JEPA 辅助损失（掩码与跨视角余弦隐空间预测，零推理与导出开销）：

```bash
python -m little_ocr.v2.train_full --arch nano --classes 3200 --jepa-lambda 0.5 --jepa-mask-ratio 0.25 --out-dir runs/v2_nano_3200_jepa
```

铸造 1,000 个零样本 CJK 原型并在 CPU 上压测 10,000 原型延迟：

```bash
python -m little_ocr.v2.mint_pack
```

## 许可证

MIT © stellarie. 用 ♡ 制作 (≧∀≦)
