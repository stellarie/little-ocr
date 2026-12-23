<div align="center">

# ♡ little-ocr ♡

**A 100% native zero-Python Rust Pan-CJK character recogniser and trainer that runs on CPU~**

English | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## What is this?

`little-ocr` is a 100% native Rust single-character OCR engine and trainer for Pan-CJK, Kana, punctuation, and ASCII, with zero Python and zero PyTorch dependencies.

> All Python code (`little_ocr/`, `tests/`, `pyproject.toml`) has been removed. The previous Python baseline is frozen at git tag `v2-python-baseline-frozen`.

- **Backbone (`.locr`)**: A 4-layer Nano-Wide ViT encoder (`32×32` grayscale -> `8×8` patch grid -> RMSNorm + SwiGLU + 2D decomposed `rel_pos_h`/`rel_pos_w`, CLS-only final block -> 128-d L2 CosFace embedding) supporting `fp32`, ternary (`t2`), and `q8` quantization.
- **Modular prototype packs (`.q8pack`)**: Decoupled `q8` cosine-prototype tables (`136 B/prototype`) covering `10,084` CJK/kana/punct/ASCII classes, sliceable into selectable packs (`jp_core`, `jp_extended`, `zh_sc`, `zh_tc`, `pan_cjk_10k`) or extensible with zero-shot characters without retraining.
- **Native Rust workspace (`native/Cargo.toml`)**: `ocr-formats`, `ocr-ffi`, `ocr-infer`, `ocr-render`, `ocr-train`, and `ocr-cli` compiled into a single native `little-ocr` binary, paired with the native Rust `ocr-det` `.ldet` text detector.
- **Device-resident Vulkan 1.3 training (`little-vk`)**: Pure-Rust glyph/scene rendering paired with GPU training (`~2,180–2,430 smp/s` on RX 6600) using Q8/T2 STE QAT, Model EMA, and asymmetric KL distillation.

You run the `little-ocr` binary or link `ocr-infer` in Rust to detect, recognise, benchmark, export, and train Pan-CJK models in milliseconds on CPU.

## Architecture

```text
+-----------------------------------------------------------------------------+
|  1. Detection (ocr-det, .ldet)                                              |
|     Input Image                                                             |
|       -> Dynamic Aspect-Ratio Tiling (detect_tiled)                         |
|       -> Q8 MobileNet-FPN (text_prob + line_kernel)                         |
|       -> Containment Dedup + unclip_box + Polygon-Masked Cropping           |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  2. Recognition (ocr-infer, .locr + .q8pack)                                |
|     32x32 Patchify (8x8 Grid)                                               |
|       -> 4-Layer Nano-Wide ViT (hidden=192, heads=6, ffn=384)               |
|          RMSNorm + SwiGLU + 2D rel_pos_h / rel_pos_w (CLS-Only Final Block) |
|       -> L2-Normalized CosFace Lookup vs 10,084-Class .q8pack               |
|          (little-gemm AVX2)                                                 |
+-----------------------------------------------------------------------------+
                                      ^
                                      : exports .locr + .q8pack
+-----------------------------------------------------------------------------+
|  3. Training (ocr-render + ocr-train)                                       |
|     Pure-Rust Glyph & Scene Renderer (ocr-render)                           |
|       -> Device-Resident Vulkan 1.3 Training (little-vk)                    |
|       -> Q8/T2 STE QAT + Model EMA + Asymmetric KL Distillation             |
+-----------------------------------------------------------------------------+
```

### Model widths

| Arch | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` size (`t2` / `q8`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## Model footprint & speed (´ ˘ `)

Verified figures for release [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) (`nano_wide` `.locr` + 10,084-class `.q8pack` + native `.ldet` detector):

| Metric | Measured value |
| :--- | :--- |
| Release | [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) |
| Disk footprint (`.locr` + `.q8pack`) | **`3.76 MiB`** |
| Inference RAM (`ocr-infer`) | **`~3.61 MB`** |
| Vocabulary coverage | **`10,084`** CJK, kana, punctuation, and ASCII classes |
| Recognition throughput (CPU AVX2, `little-gemm`) | **`~264–277 ch/s`** |
| Detector latency (`ocr-det`, `.ldet` @ `640×360` CPU) | **`48.8 ms`** |
| Vulkan 1.3 training throughput (`little-vk`, RX 6600) | **`~2,180–2,430 smp/s`** |

## Reproducible evaluation

Anyone can generate and run the built-in 1,500-item, 5-domain benchmark (`kanken`, `vn`, `hard`, `wiki`, `aozora`) using the `little-ocr` CLI:

```bash
# 1. Generate the 1,500-item 5-domain benchmark pool (300 items per domain)
native/target/release/little-ocr gen-mixed-bench \
  --out bench_pool \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts

# 2. Evaluate a rotating 300-item sample on CPU
native/target/release/little-ocr bench \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --dir bench_pool \
  --sample 300
```

Across all five evaluation domains, release [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) reaches **98–99%+** top-1 character accuracy:

| Domain | Scope | Typical Top-1 accuracy |
| :--- | :--- | :--- |
| `kanken` | Graded Kanken kanji compounds (kyu 10 to kyu 1) | `99%+` |
| `wiki` | Graded Japanese and Chinese encyclopedic articles | `99%+` |
| `aozora` | Aozora Bunko literary prose and historical orthography | `98–99%` |
| `vn` | Visual novel dialogue boxes, outlines, and varied backgrounds | `98–99%+` |
| `hard` | Vertical, tilted, low-contrast, and stressed typography | `96–98%+` |

## Requirements

- Rust toolchain (Edition 2021, `cargo`)
- Optional: `little_gemm.dll` / `liblittle_gemm.so` for runtime-validated native C GEMM acceleration (falls back to pure Rust automatically)
- Optional: Vulkan 1.3 capable GPU for `little-vk` training acceleration
- Zero Python and zero PyTorch dependencies

## Install

### 1. Build the native binary

```bash
cd native && cargo build --release -p ocr-cli
```

Cargo compiles the workspace and outputs the standalone `native/target/release/little-ocr` binary.

### 2. Verify the test suite

```bash
cd native && cargo test --release --workspace
```

Cargo runs all workspace unit and integration tests and reports all tests passing.

## Workspace & API

### Native Rust crates (`native/Cargo.toml`)

| Crate | What it does |
| :--- | :--- |
| `ocr-formats` | Binary parsers and writers for `.locr` (`fp32` / `t2` / `q8`), `.q8pack`, and `TaxonomyRegistry`. |
| `ocr-ffi` | Runtime-validated dynamic FFI to `little_gemm.dll` / `liblittle_gemm.so`. |
| `ocr-infer` | `StandaloneRecogniser` CPU inference runtime with line-batched AVX2 (`~264–277 ch/s`, `~3.61 MB` RAM) and Japanese continuity priors. |
| `ocr-render` | On-the-fly `ab_glyph` + `rayon` glyph and scene renderer for training and benchmark generation. |
| `ocr-train` | Native `Nano-Wide` trainer with Vulkan 1.3 (`little-vk`), Q8/T2 STE QAT, Model EMA, and asymmetric KL distillation. |
| `ocr-cli` | Single native CLI binary `little-ocr` with `train`, `bench`, `gen-mixed-bench`, and `export` subcommands. |

### `ocr_infer::StandaloneRecogniser`

| Method | What it does |
| :--- | :--- |
| `StandaloneRecogniser::load(locr_path, q8pack_paths)` | Loads one `.locr` backbone and one or more `.q8pack` prototype tables. |
| `encode(&mut self, cell_u8: &[u8; 1024])` | Encodes a `32×32` `u8` grayscale crop into a 128-d L2-normalized `f32` embedding. |
| `encode_batch(&mut self, cells: &[[u8; 1024]])` | Line-batched encoding of multiple `32×32` crops into 128-d L2-normalized embeddings. |
| `predict_topk(&mut self, cell_u8: &[u8; 1024], k: usize)` | Scores all loaded `.q8pack` prototypes and returns the top-k `Prediction` hits. |
| `predict_topk_batch(&mut self, cells: &[[u8; 1024]], k: usize)` | Line-batched top-k scoring across all loaded `.q8pack` prototypes. |
| `memory_footprint_bytes(&self)` | Returns a `MemoryFootprint` breakdown of backbone, prototype, and scratch bytes. |
| `using_native_gemm(&self)` | Reports whether the runtime-validated `little_gemm` library is active. |

### Worked example

```rust
use ocr_infer::StandaloneRecogniser;

let mut rec = StandaloneRecogniser::load(
    "models/little_ocr_v2_nano_wide.locr",
    &["models/pan_cjk_10k.q8pack"],
)?;

let cell = [0u8; 32 * 32];
let hits = rec.predict_topk(&cell, 5);
println!("{:?}", hits[0]);
```

## Configuration

| Setting | Where | Default |
| :--- | :--- | :--- |
| `--preset` | `little-ocr train` (`nano`, `nano_wide`) | `nano_wide` |
| `--fonts` | `little-ocr train` | `data/fonts` |
| `--bgs` | `little-ocr train` | `None` |
| `--steps` | `little-ocr train` | `500` |
| `--batch-size` | `little-ocr train` | `64` |
| `--micro-batch` | `little-ocr train` | `2` |
| `--lr` | `little-ocr train` | `3e-4` |
| `--margin-end` | `little-ocr train` | `0.0` (warm-start) / `0.15` (from-scratch) |
| `--quant` | `little-ocr train` (`fp32`, `q8`, `t2`) | `q8` |
| `--log-every` | `little-ocr train` | `10` |
| `RAYON_NUM_THREADS` | Environment variable | `4` |

## Develop (｀ω´)ゞ

Build the release binary:

```bash
cd native && cargo build --release -p ocr-cli
```

Run the full workspace test suite:

```bash
cd native && cargo test --release --workspace
```

Fine-tune a 10,084-class `nano_wide` model in native Rust:

```bash
native/target/release/little-ocr train \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts \
  --out out/nano_wide_finetune
```

Export selectable modular `.q8pack` slices:

```bash
native/target/release/little-ocr export \
  --in-q8pack models/pan_cjk_10k.q8pack \
  --out-dir out/packs
```

## License

MIT © stellarie. Made with ♡ (≧∀≦)
