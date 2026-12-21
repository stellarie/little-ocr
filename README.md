<div align="center">

# ♡ little-ocr ♡

**A 100% native zero-Python Rust Pan-CJK character recogniser and trainer that runs on CPU~**

English | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## What is this?

`little-ocr` is a 100% native Rust single-character OCR engine and trainer for Pan-CJK, Kana, alphanumerics, and historical scripts, with zero Python and zero PyTorch dependencies.

> All Python code (`little_ocr/`, `tests/`, `pyproject.toml`) has been removed. The previous Python baseline is frozen at git tag `v2-python-baseline-frozen`.

- **Backbone (`.locr`)**: A vision encoder (`32x32` grayscale -> `6x6` stride-4 pad-1 overlapping patches -> 4-layer RMSNorm/Attention/SwiGLU with final-block CLS-only -> 128-d L2 CosFace embedding) supporting `fp32`, ternary (`t2`), and `q8` quantization in `nano`, `nano_wide`, and `base` widths.
- **Modular prototype packs (`.q8pack`)**: Decoupled `q8` cosine-prototype tables (`136 B/prototype`) sliced into selectable packs (`jp_core`, `jp_extended`, `zh_sc`, `zh_tc`, `pan_cjk_10k`) that you can load individually, combine, or extend with zero-shot characters without retraining.
- **Native Rust workspace (`native/Cargo.toml`, 6 crates)**: `ocr-formats`, `ocr-ffi`, `ocr-infer`, `ocr-render`, `ocr-train`, and `ocr-cli` compiled into a single native `little-ocr` binary, paired with the native Rust `ocr-det` `.ldet` detector (`48.82 ms` on `640×360`, `23/23` workspace tests passing).
- **Line-batched inference & Japanese priors**: `encode_batch` / `predict_topk_batch` (`~277 ch/s` / `~3.6 ms/char` CPU AVX2 via `little_gemm`), pitch-anchored `em_side`, and line-level Japanese typography/script continuity priors.

You run the `little-ocr` binary or link `ocr-infer` in Rust to train, benchmark, export, and recognise characters in milliseconds on CPU.

### Architectures

| Arch | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` size (`t2` / `q8`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## Verified numbers (´ ˘ `)

All figures below come from verified CPU runs (`master` `8b436a2`) using `little-ocr bench` (`StandaloneRecogniser` with `little_gemm.dll` / `liblittle_gemm.so`) and end-to-end live runs in `chibipop`.

### Champion model: `v3_vn_climb_r4` (`3.76 MiB` on disk)

`model.locr` (`1.67 MiB`) + `pack.q8pack` (`2.08 MiB`, 10,000 CJK + kana + punct + ASCII classes), **`~3.61 MB`** inference RAM, **`274–277 ch/s`** (`~3.6 ms/char` standalone; `2.48 ms/ch` / `45.9 ms` p50 live in `chibipop`).

| Benchmark | Top-1 / Top-5 | Category breakdown |
| :--- | :--- | :--- |
| **416-img `vn_benchmark`** (oracle boxes, `7,192` chars) | **`98.58%`** / **`99.96%`** | `articles_graded` `99.02%`, `kanken` `99.28%`, `orientations` `97.78%`, **`vn_scenes` `98.38%`** (`hd_pastel` `98.84%`, `hd_dark` `98.02%`, `lowres_crop` `98.51%`, `tricky_glyphs` `98.15%`) |
| **832-img `vn_benchmark_v2`** (oracle boxes, `14,753` chars) | **`98.39%`** / **`99.93%`** | `articles_graded` `99.07%`, `kanken` `99.28%`, `orientations` `97.37%`, **`vn_scenes` `98.00%`** (`hd_pastel` `99.52%`, `hd_dark` `99.04%`, `lowres_crop` `95.20%`, `tricky_glyphs` `98.23%`) |

### End-to-end live in `chibipop` (`v3_vn_climb_r4` + `det_v3`, no oracle boxes)

| Suite | Result | Highlights |
| :--- | :--- | :--- |
| **416-img `vn_benchmark`** | **`93.85%`** CharAcc / **`55.29%`** LineExact | **`45.9 ms` p50** (`2.48 ms/ch`), every `vn_scenes` subtype `>92%`, `articles_graded/hard_ja` **`99.55%`** |
| **`bench_all.py` live stress suite** | **`6.69%`** overall CER | **`0.0%` CER (100% exact)** on `vn_hires_4lines.png` (`90/90`), `test_500x100.png` (`61/61`), `stress_kana_punct.png` (`23/23`), and `stress_vn_white.png` (`18/18`) |

### Native pipeline highlights

| Component | Measured performance & footprint |
| :--- | :--- |
| `ocr-infer` (`StandaloneRecogniser`) | Line-batched `~274–277 ch/s` (`~3.6 ms/char`) via `little_gemm` AVX2, `~3.61 MB` inference RAM |
| `ocr-det` (`.ldet` native detector) | **`48.82 ms`** on `640×360` CPU |
| `ocr-render` (`ab_glyph` + `rayon`) | `16,000` glyphs/sec on-the-fly VN-box renderer, 32× `64×64` grayscale tiles = `128 KB` RAM |
| `ocr-train` (`Nano-Wide` + `TrainArena`) | Bespoke 5-op trainer with fused CosFace, **`74.53 MB`** peak training RAM on 10,084 classes |

## Requirements

- Rust toolchain (Edition 2021, `cargo`)
- Optional: `little_gemm.dll` / `liblittle_gemm.so` for runtime-validated native C GEMM acceleration (falls back to pure Rust automatically)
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

Cargo runs all workspace unit and integration tests and reports `23/23` passing.

## Workspace & API

### Native Rust crates (`native/Cargo.toml`)

| Crate | What it does |
| :--- | :--- |
| `ocr-formats` | Binary parsers and writers for `.locr` (`fp32` / `t2` / `q8`), `.q8pack`, and `TaxonomyRegistry`. |
| `ocr-ffi` | Runtime-validated dynamic FFI to `little_gemm.dll` / `liblittle_gemm.so`. |
| `ocr-infer` | `StandaloneRecogniser` CPU inference runtime with line-batched AVX2 (`~277 ch/s`, `~3.61 MB` RAM) and Japanese continuity priors. |
| `ocr-render` | On-the-fly `ab_glyph` + `rayon` VN-box renderer (`16k` glyphs/sec, `128 KB` tile RAM). |
| `ocr-train` | Bespoke 5-op `Nano-Wide` trainer with fused CosFace and `TrainArena` (`74.53 MB` peak RAM). |
| `ocr-cli` | Single native CLI binary `little-ocr` with `train`, `bench`, and `export` subcommands. |

### `ocr_infer::StandaloneRecogniser`

| Method | What it does |
| :--- | :--- |
| `StandaloneRecogniser::load(locr_path, q8pack_paths)` | Loads one `.locr` backbone and one or more `.q8pack` prototype tables. |
| `encode(&mut self, cell_u8: &[u8; 1024])` | Encodes a `32x32` `u8` grayscale crop into a 128-d L2-normalized `f32` embedding. |
| `encode_batch(&mut self, cells: &[[u8; 1024]])` | Line-batched encoding of multiple `32x32` crops into 128-d L2-normalized embeddings. |
| `predict_topk(&mut self, cell_u8: &[u8; 1024], k: usize)` | Scores all loaded `.q8pack` prototypes and returns the top-k `Prediction` hits. |
| `predict_topk_batch(&mut self, cells: &[[u8; 1024]], k: usize)` | Line-batched top-k scoring across all loaded `.q8pack` prototypes. |
| `memory_footprint_bytes(&self)` | Returns a `MemoryFootprint` breakdown of backbone, prototype, and scratch bytes. |
| `using_native_gemm(&self)` | Reports whether the runtime-validated `little_gemm` library is active. |

### Worked example

```rust
use ocr_infer::StandaloneRecogniser;

let mut rec = StandaloneRecogniser::load(
    "runs/v3_vn_climb_r4/model.locr",
    &["runs/v3_vn_climb_r4/pack.q8pack"],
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

Run the full workspace test suite (`23/23` passing):

```bash
cd native && cargo test --release --workspace
```

Fine-tune a 10,084-class `nano_wide` model in native Rust:

```bash
native/target/release/little-ocr train --init-locr runs/v2_nano_wide_10k_q8/little_ocr_v2_nano_wide.locr --init-pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --fonts data/fonts --bgs runs/steam_vn_corpus/backgrounds --out runs/v2_native_rust_10k_q8_clean
```

Run the 416-image benchmark:

```bash
native/target/release/little-ocr bench --locr runs/v3_vn_climb_r4/model.locr --pack runs/v3_vn_climb_r4/pack.q8pack --manifest runs/vn_benchmark/manifest.json
```

Export selectable modular `.q8pack` slices:

```bash
native/target/release/little-ocr export --in-q8pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --out-dir runs/v2_nano_wide_10k_q8/packs
```

## License

MIT © stellarie. Made with ♡ (≧∀≦)
