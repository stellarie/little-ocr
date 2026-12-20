<div align="center">

# ♡ little-ocr ♡

**A tiny ternary & `q8` Pan-CJK character recogniser that runs on CPU without PyTorch~**

English | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## What is this?

`little-ocr` is a compact single-character OCR engine and text detector for Pan-CJK, Kana, alphanumerics, and historical scripts.

- **Backbone (`.locr`)**: A vision encoder (`32x32` grayscale -> `6x6` stride-4 pad-1 overlapping patches -> 4-layer RMSNorm/Attention/SwiGLU with final-block CLS-only -> 128-d L2 CosFace embedding) supporting both ternary (`t2`) and `q8` (`little_q8_gemm`) quantization in `nano`, `nano_wide`, and `base` widths.
- **Modular prototype packs (`.q8pack`)**: Decoupled `q8` cosine-prototype tables (`136 B/prototype`) sliced into selectable packs (`jp_core`, `jp_extended`, `zh_sc`, `zh_tc`, `pan_cjk_10k`) that you can load individually, combine, or extend with zero-shot characters without retraining.
- **Text detector (`.ldet`)**: `det_nano_q8_v2` (`86.8 KB` `.ldet`) with furigana-aware line kernels and anime/VN/UI hard-negative training (`0.0000` hard-neg FP rate).
- **Native Rust crates (`native/`)**: `ocr-formats` (`.locr` `t2`/`q8` + `.q8pack`), `ocr-infer` (`~1e-7` parity vs Python), and `ocr-render` (`16,000` glyphs/sec on-the-fly Rayon renderer).

You load one `.locr` backbone and one or more `.q8pack` files in Python or Rust, and get top-k character predictions in milliseconds on CPU.

### Architectures

| Arch | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` size (`t2` / `q8`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## Verified numbers (´ ˘ `)

All figures below come from verified CPU runs using `StandaloneRecogniser` with `little_gemm.dll` / `little_q8_gemm`. The new champion **`v2_nano_wide_10k_q8`** (`10,084` Pan-CJK + VN punct/alphanum classes) achieves **`97.03%`** fp32 (`0.367` loss) / **`96.81%`** q8 (`0.500` loss, `-0.22%` drop) on unseen-font validation (`30,252` samples across `37` fonts), while staying at **`3.93 MB`** disk (`1.75 MB` `.locr` + `2.18 MB` `pan_cjk.q8pack`, `<= 5 MB`) and **`3.62 MB`** resident RAM (`< 5 MB`).

### `nano_wide` Pan-CJK & curriculum runs

Training uses CJK fonts (including Noto Sans/Serif SC & TC, BIZ UDMincho, Shippori Mincho, and gyousho/sousho), hard-confusion pairs, and translucent VN-box plus 14–18 px low-res/JPEG augmentation (`render.py`).

| Run | Classes & scope | Top-1 (fp32 / q8) | CPU p50 | Resident RAM | Disk footprint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`v2_nano_wide_10k_q8`** | **10,084 Pan-CJK + VN punct/alphanum (`quant_mode="q8"`, 37 unseen-font val)** | **`97.03%`** (`0.367` loss) / **`96.81%`** (`0.500` loss, `-0.22%`) | **`3.10 ms`** | **`3.62 MB`** | **`3.93 MB`** (`1.75 MB` `.locr` + `2.18 MB` `.q8pack`) |
| `v2_nano_wide_10k_playbook` | 10,000 Pan-CJK classes (`t2`, 41 CJK fonts + 8 hard-confusion pairs + VN-box aug) | `96.49%` (`0.306` loss) / `94.58%` (`96.35%` JP 3.2k core) | `2.72 ms` (`2.85 ms` p95) | `2.42 MiB` (`1.51 MiB` on `jp_core`) | `2.71 MiB` |
| `v2_nano_wide_3200` | 3,200 classes (`t2`, 33 CJK fonts incl. Mincho/gyousho + 14–18 px low-res/JPEG) | `96.56%` / `96.06%` (`0.185` q8 loss) | `4.79 ms` | `1.52 MiB` | `1.31 MiB` |

### 416-image multi-category benchmark & detector (`v2_nano_wide_10k_q8`, `7,192` chars)

| Benchmark | Scope & framing | Measured result |
| :--- | :--- | :--- |
| 416-image multi-category overall | `7,192` chars, CPU `3.10 ms/char` p50 | **`97.22%`** char / **`72.84%`** exact line |
| `kanken` | Printed kanji subset | **`99.04%`** char / **`97.12%`** exact line |
| `orientations` | Horizontal, vertical & tilted text | **`98.45%`** char / **`84.62%`** exact line (`tilted` `99.45%` / `96.15%`) |
| `articles_graded` | Graded articles | **`98.01%`** char / **`66.35%`** exact line |
| `vn_scenes` | Visual novel scenes (`hd_pastel` / `lowres_crop`) | **`95.29%`** char (`hd_pastel` `98.68%`, `lowres_crop` `90.58%`) |
| Detector (`det_nano_q8_v2`) | Furigana-aware line kernels + anime/VN/UI hard negatives | `86.8 KB` `.ldet`, **`0.0000`** hard-neg FP rate |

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
- Optional: `little_gemm.dll` / `little_q8_gemm` for native C acceleration (falls back to chunked NumPy automatically)
- Optional: Rust toolchain for `native/` crates (`ocr-formats`, `ocr-infer`, `ocr-render`)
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

`little_ocr.v2.runtime.StandaloneRecogniser` runs inference with zero PyTorch dependency, optional native GEMM FFI, and a bounded LRU crop cache.

| Method | What it does |
| :--- | :--- |
| `encode(cell_u8, *, bypass_cache=False)` | Encodes a `32x32` `uint8` grayscale crop into a 128-d L2-normalized `float32` embedding. |
| `predict_topk(cell_u8, top_k=5, *, bypass_cache=False)` | Scores all loaded `.q8pack` prototypes and returns the top-k characters with max-aggregation. |
| `memory_footprint_bytes()` | Returns a breakdown of resident backbone, prototype, and scratch-buffer bytes. |
| `benchmark(iters=100, warmup=10)` | Measures p50/p95 CPU latency in milliseconds on a synthetic crop. |
| `clear_cache()` | Clears the bounded LRU embedding and top-k prediction caches. |

### Native Rust crates (`native/`)

| Crate | What it does |
| :--- | :--- |
| `ocr-formats` | Binary parsers and writers for `.locr` (`t2` / `q8`) backbones and `.q8pack` prototype tables. |
| `ocr-infer` | Zero-dependency Rust CPU inference runtime with `~1e-7` numerical parity vs Python. |
| `ocr-render` | On-the-fly Rayon glyph renderer achieving `16,000` glyphs/sec for training and evaluation. |

### Worked example

```python
import numpy as np
from little_ocr.v2.runtime import StandaloneRecogniser

rec = StandaloneRecogniser(
    locr_path="runs/v2_nano_wide_10k_q8/little_ocr_v2_nano_wide.locr",
    q8pack_paths=[
        "runs/v2_nano_wide_10k_q8/pan_cjk.q8pack",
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
| `--quant-mode` | `curriculum.py` (`t2`, `q8`) | `t2` |
| `--vn-punct-alphanum` / `--no-vn-punct-alphanum` | `curriculum.py` | `False` |
| `--margin-cooldown-frac` | `curriculum.py` | `0.0` |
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

Expand a 3,200-class run to 10,084 Pan-CJK + VN punct/alphanum classes in `q8` mode with modular `.q8pack` export:

```bash
python -m little_ocr.v2.curriculum --base-dir runs/v2_nano_wide_3200 --target-classes 10000 --quant-mode q8 --vn-punct-alphanum --qat-distill --modular-packs --out-dir runs/v2_nano_wide_10k_q8
```

Export selectable modular `.q8pack` slices (`jp_core`, `jp_extended`, `zh_sc`, `zh_tc`, `pan_cjk_10k`) from an existing run:

```bash
python -m little_ocr.v2.export --run-dir runs/v2_nano_wide_10k_q8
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
