<div align="center">

# ♡ little-ocr ♡

**A tiny ternary Pan-CJK character recogniser that runs on CPU without PyTorch~**

English | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## What is this?

`little-ocr` is a compact single-character OCR engine for Pan-CJK, Kana, and historical scripts.

- **Backbone (`.locr`)**: A `v2 Nano` ternary vision encoder (`32x32` grayscale -> `6x6` stride-4 pad-1 overlapping patches -> 4-layer RMSNorm/Attention/SwiGLU with final-block CLS-only -> 128-d L2 CosFace embedding).
- **Prototype pack (`.q8pack`)**: A decoupled `q8` cosine-prototype table (`136 B/prototype`) that you can hot-swap or extend with zero-shot characters without retraining.

You load a `.locr` backbone and one or more `.q8pack` files in Python, and get top-k character predictions in milliseconds on CPU.

## Verified numbers (´ ˘ `)

All figures below come from the verified 3,200-class `v2 Nano` run (`runs/v2_nano_3200`) on CPU with `little_gemm`.

| Metric | Measured value |
| :--- | :--- |
| Disk footprint (3,200 classes) | `925.8 KB` (`235.5 KB` `.locr` + `690.3 KB` `.q8pack`) |
| Resident RAM (3,200 classes) | `0.99 MB` |
| CPU p50 latency (`little_gemm`) | `3.95 ms`–`5.21 ms` |
| Top-1 on 4 unseen modern CJK fonts | `81.04%` |
| Top-1 on unseen `glyph-atlas-kanji` historical books | `51.56%` |
| Top-1 on `kmnist` test (`q8` drop `<= 0.01pp`) | `73.29%` |
| Zero-shot 1,000 unseen CJK prototypes (top-1 / top-5) | `51.00%` / `63.70%` |
| Live CPU p50 latency at 10,000 prototypes | `10.03 ms` (`1.90 MB` resident RAM) |

## Requirements

- Python `>= 3.11`
- `numpy`, `pillow >= 13`, `fonttools`, `pyarrow`
- Optional: `little_gemm.dll` for native C acceleration (falls back to chunked NumPy automatically)
- Optional: `torch` for training and QAT export only (not needed at inference)

## Install

### 1. Install the package

```bash
pip install -e .
```

Pip installs `little-ocr` in editable mode along with its core runtime dependencies.

### 2. Verify the test suite

```bash
python -m pytest tests/ -v
```

Pytest runs the v2 data, model, export, and standalone runtime tests and reports all passing.

## API

`little_ocr.v2.runtime.StandaloneRecogniser` runs inference with zero PyTorch dependency, optional `little_gemm.dll` FFI, and a bounded LRU crop cache.

| Method | What it does |
| :--- | :--- |
| `encode(cell_u8, *, bypass_cache=False)` | Encodes a `32x32` `uint8` grayscale crop into a 128-d L2-normalized `float32` embedding. |
| `predict_topk(cell_u8, top_k=5, *, bypass_cache=False)` | Scores all loaded `.q8pack` prototypes and returns the top-k characters with max-aggregation. |
| `memory_footprint_bytes()` | Returns a breakdown of resident backbone, prototype, and scratch-buffer bytes. |
| `benchmark(iters=100, warmup=10)` | Measures p50/p95 CPU latency in milliseconds on a synthetic crop. |
| `clear_cache()` | Clears the bounded LRU embedding and top-k prediction caches. |

### Worked example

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

## Configuration

| Setting | Where | Default |
| :--- | :--- | :--- |
| `cache_size` | `StandaloneRecogniser.__init__` | `256` |
| `use_little_gemm` | `StandaloneRecogniser.__init__` | `True` |
| `q8_chunk_size` | `StandaloneRecogniser.__init__` | `1024` |
| `--jepa-lambda` | `train_full.py` / `shootout.py` | `0.0` |
| `--jepa-mask-ratio` | `train_full.py` / `shootout.py` | `0.25` |
| `--jepa-cross-view` / `--no-jepa-cross-view` | `train_full.py` / `shootout.py` | `True` |

## Develop (｀ω´)ゞ

Run the full test suite:

```bash
python -m pytest tests/ -v
```

Train and export a `v2 Nano` backbone and `.q8pack` prototype table:

```bash
python -m little_ocr.v2.train_full --arch nano --classes 3200 --out-dir runs/v2_nano_3200
```

Enable the opt-in JEPA auxiliary loss (masked + cross-view cosine latent prediction, zero inference or export overhead):

```bash
python -m little_ocr.v2.train_full --arch nano --classes 3200 --jepa-lambda 0.5 --jepa-mask-ratio 0.25 --out-dir runs/v2_nano_3200_jepa
```

Mint 1,000 zero-shot CJK prototypes and benchmark 10,000 prototypes on CPU:

```bash
python -m little_ocr.v2.mint_pack
```

## License

MIT © stellarie. Made with ♡ (≧∀≦)
