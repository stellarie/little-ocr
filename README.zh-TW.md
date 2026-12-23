<div align="center">

# ♡ little-ocr ♡

**100% 原生零 Python 的 Rust 泛中日韓字元辨識與訓練引擎，純 CPU 執行~**

[English](README.md) | [简体中文](README.zh-CN.md) | 繁體中文 | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## 這是什麼？

`little-ocr` 是一款 100% 原生 Rust 實作的精巧型單字 OCR 引擎與訓練器，面向泛中日韓漢字、假名、標點與 ASCII，零 Python 且零 PyTorch 依賴。

> 所有 Python 程式碼（`little_ocr/`、`tests/`、`pyproject.toml`）皆已移除；先前的 Python 基線已凍結於 Git 標籤 `v2-python-baseline-frozen`。

- **主幹網路（`.locr`）**：4 層 Nano-Wide ViT 視覺編碼器（`32×32` 灰階輸入 -> `8×8` 分塊網格 -> RMSNorm + SwiGLU + 二維分解 `rel_pos_h`/`rel_pos_w`，末層僅保留 CLS -> 128 維 L2 CosFace 向量），支援 `fp32`、三值化（`t2`）與 `q8` 量化。
- **模組化原型包（`.q8pack`）**：解耦的 `q8` 餘弦原型表（`136 B/prototype`），涵蓋 `10,084` 類 CJK/假名/標點/ASCII 字元，可依需求切分為獨立原型包（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`），或免重新訓練擴充零樣本字元。
- **原生 Rust 工作區（`native/Cargo.toml`）**：`ocr-formats`、`ocr-ffi`、`ocr-infer`、`ocr-render`、`ocr-train` 與 `ocr-cli` 編譯為單一原生二進位檔 `little-ocr`，並搭配原生 Rust `ocr-det` `.ldet` 文字偵測器。
- **裝置常駐 Vulkan 1.3 訓練（`little-vk`）**：純 Rust 字形/場景算繪搭配 GPU 訓練（RX 6600 達 `~2,180–2,430 smp/s`），支援 Q8/T2 STE QAT、Model EMA 與非對稱 KL 蒸餾。

直接執行 `little-ocr` 二進位檔或在 Rust 中連結 `ocr-infer`，即可於 CPU 上以毫秒級延遲完成偵測、辨識、評測、匯出與訓練。

## 架構概覽

```text
+-----------------------------------------------------------------------------+
|  1. 文字偵測 (ocr-det, .ldet)                                               |
|     輸入影像                                                                |
|       -> 動態寬高比分塊 (detect_tiled)                                      |
|       -> Q8 MobileNet-FPN (text_prob + line_kernel)                         |
|       -> 包含去重 + unclip_box + 多邊形遮罩裁剪                             |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  2. 字元辨識 (ocr-infer, .locr + .q8pack)                                   |
|     32x32 分塊 (8x8 網格)                                                   |
|       -> 4 層 Nano-Wide ViT (hidden=192, heads=6, ffn=384)                  |
|          RMSNorm + SwiGLU + 二維分解 rel_pos_h / rel_pos_w (末層僅 CLS)     |
|       -> L2 正規化 CosFace 檢索 10,084 類 .q8pack (little-gemm AVX2)        |
+-----------------------------------------------------------------------------+
                                      ^
                                      : 匯出 .locr + .q8pack
+-----------------------------------------------------------------------------+
|  3. 原生訓練 (ocr-render + ocr-train)                                       |
|     純 Rust 字形與場景算繪器 (ocr-render)                                   |
|       -> 裝置常駐 Vulkan 1.3 訓練 (little-vk)                               |
|       -> Q8/T2 STE QAT + Model EMA + 非對稱 KL 蒸餾                         |
+-----------------------------------------------------------------------------+
```

### 模型寬度

| 架構 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` 大小（`t2` / `q8`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## 模型體積與速度 (´ ˘ `)

發行版 [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2)（`nano_wide` `.locr` + 10,084 類 `.q8pack` + 原生 `.ldet` 偵測器）的實測指標：

| 指標 | 實測值 |
| :--- | :--- |
| 發行版本 | [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) |
| 磁碟佔用（`.locr` + `.q8pack`） | **`3.76 MiB`** |
| 推論記憶體（`ocr-infer`） | **`~3.61 MB`** |
| 詞彙覆蓋 | **`10,084`** 類 CJK、假名、標點與 ASCII |
| 辨識吞吐（CPU AVX2，`little-gemm`） | **`~264–277 ch/s`** |
| 偵測延遲（`ocr-det`，`.ldet` @ `640×360` CPU） | **`48.8 ms`** |
| Vulkan 1.3 訓練吞吐（`little-vk`，RX 6600） | **`~2,180–2,430 smp/s`** |

## 可重現評測

任何人都可以使用 `little-ocr` CLI 產生並執行內建的 1,500 筆 5 領域評測集（`kanken`、`vn`、`hard`、`wiki`、`aozora`）：

```bash
# 1. 產生 1,500 筆 5 領域評測池（每領域 300 筆）
native/target/release/little-ocr gen-mixed-bench \
  --out bench_pool \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts

# 2. 在 CPU 上評測輪換抽取的 300 筆樣本
native/target/release/little-ocr bench \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --dir bench_pool \
  --sample 300
```

在全部五個評測領域中，發行版 [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) 的 Top-1 字元準確率達到 **98–99%+**：

| 領域 | 評測範圍 | 典型 Top-1 準確率 |
| :--- | :--- | :--- |
| `kanken` | 漢字檢定分級詞組（10 級至 1 級） | `99%+` |
| `wiki` | 分級日文與中文百科文章 | `99%+` |
| `aozora` | 青空文庫文學散文與舊字體文本 | `98–99%` |
| `vn` | 視覺小說對話框、描邊與多樣背景 | `98–99%+` |
| `hard` | 直排、傾斜、低對比度與壓力排版文本 | `96–98%+` |

## 系統需求

- Rust 工具鏈（Edition 2021，`cargo`）
- 選用：`little_gemm.dll` / `liblittle_gemm.so`，用於執行期驗證的原生 C GEMM 加速（未安裝時自動降級為純 Rust）
- 選用：支援 Vulkan 1.3 的 GPU，用於 `little-vk` 訓練加速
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

Cargo 會執行工作區的全部單元測試與整合測試，並回報全部通過。

## 工作區與 API

### 原生 Rust crate（`native/Cargo.toml`）

| Crate | 功能說明 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`fp32` / `t2` / `q8`）、`.q8pack` 與 `TaxonomyRegistry` 的二進位讀寫解析函式庫。 |
| `ocr-ffi` | 面向 `little_gemm.dll` / `liblittle_gemm.so` 的執行期驗證動態 FFI。 |
| `ocr-infer` | `StandaloneRecogniser` CPU 推論執行期，支援 AVX2 行級批次推論（`~264–277 ch/s`，`~3.61 MB` 記憶體）與日文連續性先驗。 |
| `ocr-render` | 基於 `ab_glyph` + `rayon` 的即時字形與場景算繪器，用於訓練與評測集產生。 |
| `ocr-train` | 原生 `Nano-Wide` 訓練器，支援 Vulkan 1.3（`little-vk`）、Q8/T2 STE QAT、Model EMA 與非對稱 KL 蒸餾。 |
| `ocr-cli` | 單一原生 CLI 二進位檔 `little-ocr`，提供 `train`、`bench`、`gen-mixed-bench` 與 `export` 子命令。 |

### `ocr_infer::StandaloneRecogniser`

| 方法 | 功能說明 |
| :--- | :--- |
| `StandaloneRecogniser::load(locr_path, q8pack_paths)` | 載入一個 `.locr` 主幹與一個或多個 `.q8pack` 原型表。 |
| `encode(&mut self, cell_u8: &[u8; 1024])` | 將 `32×32` `u8` 灰階切片編碼為 128 維 L2 正規化 `f32` 向量。 |
| `encode_batch(&mut self, cells: &[[u8; 1024]])` | 對多個 `32×32` 灰階切片執行行級批次編碼，輸出 128 維 L2 正規化向量。 |
| `predict_topk(&mut self, cell_u8: &[u8; 1024], k: usize)` | 對所有已載入的 `.q8pack` 原型計分並回傳 top-k `Prediction` 結果。 |
| `predict_topk_batch(&mut self, cells: &[[u8; 1024]], k: usize)` | 對所有已載入的 `.q8pack` 原型執行行級批次 top-k 計分。 |
| `memory_footprint_bytes(&self)` | 回傳主幹、原型與暫存緩衝區的 `MemoryFootprint` 位元組明細。 |
| `using_native_gemm(&self)` | 回報執行期驗證的 `little_gemm` 加速函式庫是否已啟用。 |

### 使用範例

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

執行完整工作區測試套件：

```bash
cd native && cargo test --release --workspace
```

使用原生 Rust 微調 10,084 類 `nano_wide` 模型：

```bash
native/target/release/little-ocr train \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts \
  --out out/nano_wide_finetune
```

匯出可選模組化 `.q8pack` 切片：

```bash
native/target/release/little-ocr export \
  --in-q8pack models/pan_cjk_10k.q8pack \
  --out-dir out/packs
```

## 授權條款

MIT © stellarie. 用 ♡ 製作 (≧∀≦)
