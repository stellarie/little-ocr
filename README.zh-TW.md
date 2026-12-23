<div align="center">

# ♡ little-ocr ♡

**100% 原生零 Python 的 Rust 泛中日韓字元辨識與訓練引擎，純 CPU 執行~**

[English](README.md) | [简体中文](README.zh-CN.md) | 繁體中文 | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## 這是什麼？

`little-ocr` 是一款 100% 原生 Rust 實作的精巧型單字 OCR 引擎與訓練器，面向泛中日韓漢字、假名、英數字與古籍字體，零 Python 且零 PyTorch 依賴。

> 所有 Python 程式碼（`little_ocr/`、`tests/`、`pyproject.toml`）皆已移除；先前的 Python 基線已凍結於 Git 標籤 `v2-python-baseline-frozen`。

- **主幹網路（`.locr`）**：視覺編碼器（`32x32` 灰階輸入 -> `6x6` 步幅 4 填充 1 重疊分塊 -> 4 層 RMSNorm/Attention/SwiGLU 且末層僅保留 CLS -> 128 維 L2 CosFace 向量），支援 `fp32`、三值化（`t2`）與 `q8` 量化，提供 `nano`、`nano_wide` 與 `base` 三種寬度設定。
- **模組化原型包（`.q8pack`）**：解耦的 `q8` 餘弦原型表（`136 B/prototype`），可依需求切分為獨立原型包（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`），支援單獨載入、組合載入或免重新訓練擴充零樣本字元。
- **原生 Rust 工作區（`native/Cargo.toml`，6 個 crate）**：`ocr-formats`、`ocr-ffi`、`ocr-infer`、`ocr-render`、`ocr-train` 與 `ocr-cli`，編譯為單一原生二進位檔 `little-ocr`，並搭配原生 Rust `ocr-det` `.ldet` 偵測器（`640×360` 僅 `48.82 ms`，工作區測試 `27/27` 通過）。
- **裝置常駐 Vulkan 訓練（`little-vk`）**：RX 6600 上 GPU 訓練吞吐達 `~2,330–2,434 smp/s`（較 CPU AVX2 快約 12–17×），配備 2× 擴充 VN 背景（`1,726` 張）與 `72` 個活躍字體。
- **行級批次推論與日文先驗**：支援 `encode_batch` / `predict_topk_batch`（經 `little_gemm` CPU AVX2 達 `~272 ch/s`）、字距錨定 `em_side` 與行級日文排版/文字連續性先驗。

直接執行 `little-ocr` 二進位檔或在 Rust 中連結 `ocr-infer`，即可於 CPU 上以毫秒級延遲完成訓練、評測、匯出與字元辨識。

### 模型架構

| 架構 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` 大小（`t2` / `q8`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## 實測數據 (´ ˘ `)

以下數據皆來自發行版 [`v1.1`](https://github.com/stellarie/little-ocr/releases/tag/v1.1)（`v4_vk_r3` + `det_nano_q8_v3`）上 `little-ocr bench`（`StandaloneRecogniser` 搭配 `little_gemm.dll` / `liblittle_gemm.so`）與先前 `chibipop` 端對端實機執行的實測結果。

### 冠軍模型：`v4_vk_r3`（[`v1.1`](https://github.com/stellarie/little-ocr/releases/tag/v1.1)，磁碟佔用 `3.76 MiB`）

`little_ocr_v2_nano_wide.locr`（`1,755,051 B`）+ `pan_cjk_10k.q8pack`（`2,185,259 B`，10,000 類 CJK + 假名 + 標點 + ASCII），推論記憶體 **`~3.61 MB`**，CPU AVX2 吞吐 **`~272 ch/s`**。

| 評測集 | Top-1 / Top-5 | 分類明細 |
| :--- | :--- | :--- |
| **416 張 `vn_benchmark`**（oracle 框，`7,192` 字） | **`99.35%`** / **`99.97%`** | **`vn_scenes` `99.68%`**、`articles_graded` `99.49%`、`kanken` `99.28%`、`orientations` `98.45%` |
| **832 張 `vn_benchmark_v2`**（oracle 框，`14,753` 字） | **`98.85%`** / **`99.91%`** | **`vn_scenes` `98.59%`**、`lowres_crop` `96.88%`、`articles_graded` `99.54%`、`kanken` `99.28%`、`orientations` `97.66%` |
| **輪換 300/1,500 `mixed_benchmark_pool`**（`kanken` / `vn` / `hard` / `wiki` / `aozora`，28 字體） | **`98.19%`** 平均（3 次抽樣） / **`99.76%`** | `kanken` `99.73%`、`wiki` `99.03%`、`aozora` `98.71%`、`vn` `98.67%`、`hard` `96.15%` |

### `chibipop` 端對端實機表現（`v3_vn_climb_r4` + `det_v3`，無 oracle 框）

> 以上為上一代冠軍 `v3_vn_climb_r4` + `det_v3` 的實測數據（`v4_vk_r3` 的 `chibipop` 端對端實機評測待補測）。

| 測試集 | 結果 | 亮點 |
| :--- | :--- | :--- |
| **416 張 `vn_benchmark`** | **`93.85%`** CharAcc / **`55.29%`** LineExact | **`45.9 ms` p50**（`2.48 ms/ch`），所有 `vn_scenes` 子類皆 `>92%`，`articles_graded/hard_ja` 達 **`99.55%`** |
| **`bench_all.py` 實機壓力測試** | **`6.69%`** 總體 CER | `vn_hires_4lines.png`（`90/90`）、`test_500x100.png`（`61/61`）、`stress_kana_punct.png`（`23/23`）、`stress_vn_white.png`（`18/18`）皆達 **`0.0%` CER（100% 精確）** |

### 原生管線指標

| 元件 | 實測效能與資源佔用 |
| :--- | :--- |
| `ocr-infer`（`StandaloneRecogniser`） | 經 `little_gemm` AVX2 行級批次推論達 `~272 ch/s`，推論記憶體 `~3.61 MB` |
| `ocr-det`（`.ldet` 原生偵測器） | `640×360` CPU 實測 **`48.82 ms`** |
| `ocr-render`（`ab_glyph` + `rayon`） | 即時 VN 對話框算繪器達 `16,000` 字形/秒，32× `64×64` 灰階圖磚僅佔 `128 KB` 記憶體 |
| `ocr-train`（`Nano-Wide` + `little-vk` / `TrainArena`） | 經 `little-vk` 裝置常駐 Vulkan 訓練（RX 6600 達 **`~2,330–2,434 smp/s`**，較 CPU AVX2 快約 12–17×；`1,726` 張 VN 背景、`72` 個活躍字體）；CPU `TrainArena` 10,084 類峰值記憶體 **`74.53 MB`** |

## 系統需求

- Rust 工具鏈（Edition 2021，`cargo`）
- 選用：`little_gemm.dll` / `liblittle_gemm.so`，用於執行期驗證的原生 C GEMM 加速（未安裝時自動降級為純 Rust）
- 零 Python、零 PyTorch 依賴

## 安裝

### 1. 建置原生二進位檔

```bash
cd native && cargo build --release -p ocr-cli
```

Cargo 會編譯整個工作區並輸出獨立的 `native/target/release/little-ocr` 二進位檔。

### 2. 執行測試套件

```bash
cd native && cargo test --release --workspace
```

Cargo 會執行工作區的全部單元測試與整合測試，並回報 `27/27` 通過。

## 工作區與 API

### 原生 Rust crate（`native/Cargo.toml`）

| Crate | 功能說明 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`fp32` / `t2` / `q8`）、`.q8pack` 與 `TaxonomyRegistry` 的二進位讀寫解析函式庫。 |
| `ocr-ffi` | 面向 `little_gemm.dll` / `liblittle_gemm.so` 的執行期驗證動態 FFI。 |
| `ocr-infer` | `StandaloneRecogniser` CPU 推論執行期，支援 AVX2 行級批次推論（`~277 ch/s`，`~3.61 MB` 記憶體）與日文連續性先驗。 |
| `ocr-render` | 基於 `ab_glyph` + `rayon` 的即時 VN 對話框算繪器（`16k` 字形/秒，`128 KB` 圖磚記憶體）。 |
| `ocr-train` | 客製 5 算子 `Nano-Wide` 訓練器，內建融合 CosFace 與 `TrainArena`（峰值記憶體 `74.53 MB`）。 |
| `ocr-cli` | 單一原生 CLI 二進位檔 `little-ocr`，提供 `train`、`bench` 與 `export` 子命令。 |

### `ocr_infer::StandaloneRecogniser`

| 方法 | 功能說明 |
| :--- | :--- |
| `StandaloneRecogniser::load(locr_path, q8pack_paths)` | 載入一個 `.locr` 主幹與一個或多個 `.q8pack` 原型表。 |
| `encode(&mut self, cell_u8: &[u8; 1024])` | 將 `32x32` `u8` 灰階切片編碼為 128 維 L2 正規化 `f32` 向量。 |
| `encode_batch(&mut self, cells: &[[u8; 1024]])` | 對多個 `32x32` 灰階切片執行行級批次編碼，輸出 128 維 L2 正規化向量。 |
| `predict_topk(&mut self, cell_u8: &[u8; 1024], k: usize)` | 對所有已載入的 `.q8pack` 原型計分並回傳 top-k `Prediction` 結果。 |
| `predict_topk_batch(&mut self, cells: &[[u8; 1024]], k: usize)` | 對所有已載入的 `.q8pack` 原型執行行級批次 top-k 計分。 |
| `memory_footprint_bytes(&self)` | 回傳主幹、原型與暫存緩衝區的 `MemoryFootprint` 位元組明細。 |
| `using_native_gemm(&self)` | 回報執行期驗證的 `little_gemm` 加速函式庫是否已啟用。 |

### 使用範例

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

## 設定

| 參數 | 位置 | 預設值 |
| :--- | :--- | :--- |
| `--preset` | `little-ocr train`（`nano`、`nano_wide`） | `nano_wide` |
| `--fonts` | `little-ocr train` | `data/fonts` |
| `--bgs` | `little-ocr train` | `None` |
| `--steps` | `little-ocr train` | `500` |
| `--batch-size` | `little-ocr train` | `64` |
| `--micro-batch` | `little-ocr train` | `2` |
| `--lr` | `little-ocr train` | `3e-4` |
| `--margin-end` | `little-ocr train` | `0.0`（熱啟動）/ `0.15`（從頭訓練） |
| `--quant` | `little-ocr train`（`fp32`、`q8`、`t2`） | `q8` |
| `--log-every` | `little-ocr train` | `10` |
| `RAYON_NUM_THREADS` | 環境變數 | `4` |

## 開發 (｀ω´)ゞ

建置發行版二進位檔：

```bash
cd native && cargo build --release -p ocr-cli
```

執行完整工作區測試套件（`27/27` 通過）：

```bash
cd native && cargo test --release --workspace
```

使用原生 Rust 微調 10,084 類 `nano_wide` 模型：

```bash
native/target/release/little-ocr train --init-locr runs/v2_nano_wide_10k_q8/little_ocr_v2_nano_wide.locr --init-pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --fonts data/fonts --bgs runs/steam_vn_corpus/backgrounds --out runs/v2_native_rust_10k_q8_clean
```

執行 416 張多類別評測：

```bash
native/target/release/little-ocr bench --locr runs/v3_vn_climb_r4/model.locr --pack runs/v3_vn_climb_r4/pack.q8pack --manifest runs/vn_benchmark/manifest.json
```

匯出可選模組化 `.q8pack` 切片：

```bash
native/target/release/little-ocr export --in-q8pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --out-dir runs/v2_nano_wide_10k_q8/packs
```

## 授權條款

MIT © stellarie. 用 ♡ 製作 (≧∀≦)
