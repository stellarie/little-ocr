<div align="center">

# ♡ little-ocr ♡

**A tiny ternary Pan-CJK character recogniser that runs on CPU without PyTorch~**

English | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## What is this?

`little-ocr` is a compact single-character OCR engine for Pan-CJK, Kana, alphanumerics, and historical scripts.

- **Backbone (`.locr`)**: A ternary vision encoder (`32x32` grayscale -> `6x6` stride-4 pad-1 overlapping patches -> 4-layer RMSNorm/Attention/SwiGLU with final-block CLS-only -> 128-d L2 CosFace embedding) available in `nano`, `nano_wide`, and `base` widths.
- **Modular prototype packs (`.q8pack`)**: Decoupled `q8` cosine-prototype tables (`136 B/prototype`) sliced into selectable packs (`jp_core`, `jp_extended`, `zh_sc`, `zh_tc`, `pan_cjk_10k`) that you can load individually, combine, or extend with zero-shot characters without retraining.

You load one `.locr` backbone and one or more `.q8pack` files in Python, and get top-k character predictions in milliseconds on CPU.

### Architectures

| Arch | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` size |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` |
| `base` | `256` | `8` | `512` | `128` | — |

## Verified numbers (´ ˘ `)

All figures below come from verified CPU runs using `StandaloneRecogniser` with `little_gemm.dll`. The `predict_topk` fast path (`np.argpartition`, pre-cached `ws_u16`, and vectorized `as_strided` patchify) brings 10,000-prototype CPU latency from `11.80 ms` down to **`2.72 ms/char` p50** (`2.85 ms` p95) — a **4.33×** speedup.

### `nano_wide` Pan-CJK & curriculum runs

Training uses 41 CJK fonts (including Noto Sans/Serif SC & TC, BIZ UDMincho, Shippori Mincho, and gyousho/sousho), 8 hard-confusion pairs, and translucent VN-box plus 14–18 px low-res/JPEG augmentation (`render.py`).

| Run | Classes & scope | Top-1 (fp32 / q8) | CPU p50 (`little_gemm`) | Resident RAM | Disk footprint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `v2_nano_wide_3200` | 3,200 classes (33 CJK fonts incl. Mincho/gyousho + 14–18 px low-res/JPEG) | `96.56%` / `96.06%` (`0.185` q8 loss) | `4.79 ms` | `1.52 MiB` | `1.31 MiB` |
| `v2_nano_wide_10k_playbook` | 10,000 Pan-CJK classes (41 CJK fonts + 8 hard-confusion pairs + VN-box aug) | `96.49%` (`0.306` loss) / `94.58%` (`96.35%` JP 3.2k core) | `2.72 ms` (`2.85 ms` p95) | `2.42 MiB` (`1.51 MiB` on `jp_core`) | `2.71 MiB` |
| `v2_nano_wide_10k_alphanum` | 10,195 classes (+195 ASCII/fullwidth alphanumerics & CJK punct) | `94.79%` / `89.65%` | `10.31 ms` | `2.45 MiB` | — |

### Multi-category & real VN end-to-end benchmarks (`v2_nano_wide_10k_playbook`)

| Benchmark | Scope & framing | Measured result |
| :--- | :--- | :--- |
| 416-image multi-category overall | Line-relative 26/32 em-box framing | `95.06%` |
| `kanken` | Printed kanji subset | `99.04%` |
| `articles_graded` / `zh_sc_tc` | Graded articles & SC/TC text | `96.76%` / `95.47%` |
| `orientations` | Horizontal & vertical text | `96.60%` |
| `vn_scenes` / HD | Visual novel scenes (all / HD) | `91.52%` / `98.18%` |
| Real VN end-to-end (`little-det` + `little-ocr` 10k) | 51 JP/ZH Steam VN screenshots, bounded expansion | `99.8 ms` mean/dialogue box (`31.1 ms` `det` + `68.6 ms` `rec`) |

### `nano` baseline & zero-shot (`runs/v2_nano_3200`)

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

## Configuration

| Setting | Where | Default |
| :--- | :--- | :--- |
| `cache_size` | `StandaloneRecogniser.__init__` | `256` |
| `use_little_gemm` | `StandaloneRecogniser.__init__` | `True` |
| `q8_chunk_size` | `StandaloneRecogniser.__init__` | `1024` |
| `--arch` | `train_full.py` (`nano`, `nano_wide`, `base`) | `nano` |
| `--qat-distill` / `--no-qat-distill` | `train_full.py` / `curriculum.py` | `False` |
| `--modular-packs` / `--no-modular-packs` | `train_full.py` / `curriculum.py` | `False` |
| `--kuzushiji-parquet-dir` | `train_full.py` / `curriculum.py` | `None` |
| `--include-punct-alphanum` / `--no-include-punct-alphanum` | `curriculum.py` | `False` |
| `--freeze-t2-frac` | `curriculum.py` | `0.15` |
| `--jepa-lambda` | `train_full.py` / `curriculum.py` / `shootout.py` | `0.0` |
| `--jepa-mask-ratio` | `train_full.py` / `curriculum.py` / `shootout.py` | `0.25` |
| `--jepa-cross-view` / `--no-jepa-cross-view` | `train_full.py` / `curriculum.py` / `shootout.py` | `True` |

## Develop (｀ω´)ゞ

Run the full test suite:

```bash
python -m pytest tests/ -v
```

Train and export a `nano_wide` 3,200-class backbone with QAT distillation:

```bash
python -m little_ocr.v2.train_full --arch nano_wide --classes 3200 --qat-distill --out-dir runs/v2_nano_wide_3200
```

Expand a 3,200-class run to 10,000 Pan-CJK classes with curriculum training and modular `.q8pack` export:

```bash
python -m little_ocr.v2.curriculum --base-dir runs/v2_nano_wide_3200 --target-classes 10000 --qat-distill --modular-packs --out-dir runs/v2_nano_wide_10k_playbook
```

Export selectable modular `.q8pack` slices (`jp_core`, `jp_extended`, `zh_sc`, `zh_tc`, `pan_cjk_10k`) from an existing run:

```bash
python -m little_ocr.v2.export --run-dir runs/v2_nano_wide_10k_playbook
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
