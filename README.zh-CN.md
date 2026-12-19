<div align="center">

# ♡ little-ocr ♡

**无需 PyTorch、可在 CPU 上运行的轻量级三值化泛中日韩字符识别器~**

[English](README.md) | 简体中文 | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## 这是什么？

`little-ocr` 是一款面向泛中日韩汉字、假名与古籍字体的紧凑型单字 OCR 引擎。

- **主干网络（`.locr`）**：`v2 Nano` 三值化视觉编码器（`32x32` 灰度输入 -> `6x6` 步幅 4 填充 1 重叠分块 -> 4 层 RMSNorm/Attention/SwiGLU 且末层仅保留 CLS -> 128 维 L2 CosFace 向量）。
- **原型包（`.q8pack`）**：解耦的 `q8` 余弦原型表（`136 B/prototype`），无需重新训练即可热替换或追加零样本字符。

在 Python 中加载一个 `.locr` 主干与一个或多个 `.q8pack` 文件，即可在 CPU 上以毫秒级延迟获取 top-k 字符预测。

## 实测数据 (´ ˘ `)

以下数据全部来自 `runs/v2_nano_3200` 中经过验证的 3,200 类 `v2 Nano` 模型在 CPU（`little_gemm`）上的实测结果。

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
    locr_path="runs/v2_nano_3200/little_ocr_v2_nano.locr",
    q8pack_paths=[
        "runs/v2_nano_3200/pan_cjk.q8pack",
        "runs/v2_nano_3200/zeroshot_1000.q8pack",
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
| `--jepa-lambda` | `train_full.py` / `shootout.py` | `0.0` |
| `--jepa-mask-ratio` | `train_full.py` / `shootout.py` | `0.25` |
| `--jepa-cross-view` / `--no-jepa-cross-view` | `train_full.py` / `shootout.py` | `True` |

## 开发 (｀ω´)ゞ

运行完整测试套件：

```bash
python -m pytest tests/ -v
```

训练并导出 `v2 Nano` 主干网络与 `.q8pack` 原型表：

```bash
python -m little_ocr.v2.train_full --arch nano --classes 3200 --out-dir runs/v2_nano_3200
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
