<div align="center">

# ♡ little-ocr ♡

**100% 原生零 Python 的 Rust 泛中日韓字元辨識與訓練引擎，純 CPU 執行~**

[English](README.md) · [简体中文](README.zh-CN.md) · 繁體中文 · [日本語](README.ja.md)

`stellarie/little-ocr` (≧∀≦)

</div>

## 這是什麼？

`little-ocr` 是一款 100% 原生 Rust 實作的泛中日韓文字偵測、單字辨識與訓練引擎，純 CPU 執行，零 Python 且零 PyTorch 依賴。

> 所有 Python 程式碼（`little_ocr/`、`tests/`、`pyproject.toml`）皆已移除；先前的 Python 基線已凍結於 Git 標籤 `v2-python-baseline-frozen`。

- **端對端 CPU 技術棧（總計 `3.91 MiB`）。** 結合 `56.3K` 參數的 `.ldet` 偵測器（`~100 KiB`）、`1.52M` 參數的 `.locr` Nano-Wide ViT 編碼器、`1.29M` 參數的 `.q8pack` 原型表（`10,084` 類）以及選用的 `64.6 KiB` 行上下文配接器。
- **原生 Rust 工作區與 Vulkan 1.3 訓練器。** 7 個 crate（`ocr-formats`、`ocr-ffi`、`ocr-infer`、`ocr-det`、`ocr-render`、`ocr-train`、`ocr-cli`）編譯為單一 `little-ocr` 二進位檔，內建純 Rust `little-vk` GPU 訓練。

直接執行 `little-ocr` 或在 Rust 中連結 `ocr-infer`，即可於 CPU 上以毫秒級延遲完成泛中日韓偵測、辨識、評測、匯出與訓練 ♡

<p align="center"><img src="docs/neko_walkthrough.gif" alt="little-ocr 辨識漢字貓的五階段流程動圖：依序展示螢幕裁剪輸入、ocr-det 文字偵測、8x8 分塊網格、具二維相對位置注意力的 4 層 Nano-Wide ViT 以及 .q8pack CosFace 原型檢索。" width="860"></p>

## 為什麼 2.88M 參數能在 CPU 上讀懂 10,084 個 CJK 字元 (´ ˘ `)

多數 CJK OCR 方案依賴 Python 或 ONNX Runtime，動輒需要數十至數百 MB 權重。`little-ocr` 將架構設計、量化策略與執行期協同最佳化，把完整的偵測與辨識棧收進 **`2.88M` 參數（`3.91 MiB`）**：

1. **零框架稅。** 純 Rust 搭配執行期驗證的 `little-gemm` AVX2 核心，讓 CPU 週期全數用於矩陣運算，省去直譯器與圖執行期負擔（`~264–277 ch/s`，`~3.61 MB` 記憶體）。
2. **因子化 CosFace + `.q8pack`。** 以 `1.52M` 參數 ViT 將 `32×32` 切片編碼為 `128-D` 單位向量，再透過單次 AVX2 GEMM 與 `10,084` 個 Q8 原型（`136 B/類`）內積，省去沉重的自回歸解碼器；解耦原型表可按區域切分（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）或免重訓零樣本擴字。
3. **L2 快取級偵測器（`56.3K` 參數）。** `~100 KiB` 的 Q8 MobileNet-FPN `.ldet` 模型可常駐 CPU L2 快取（`640×360` 僅 `48.8 ms`），搭配動態寬高比分塊（`detect_tiled`）與多邊形遮罩裁剪，保留密集文本與小字的銳利輪廓。
4. **二維分解 `rel_pos` + `64.6 KiB` 行上下文配接器。** 分解式 `rel_pos_h`/`rel_pos_w` 偏置（僅 `+3.56 KiB`）讓 ViT 注意力對裁剪微移保持平移不變性；選用的 `64.6 KiB` 雙向行上下文配接器專責分辨易混淆字（`I/l/1`、`ー/一`、`っ/つ`）。
5. **裝置常駐 Vulkan 1.3 QAT（`little-vk`）。** 純 Rust 字形合成直連 GPU 訓練（RX 6600 約 `~2,180–2,430 smp/s`），內建 Q8/T2 STE 量化感知訓練、Model EMA 與非對稱 KL 蒸餾，讓量化權重在零 Python 環境下*直接於量化約束內*收斂。

## 架構總覽

<p align="center"><img src="docs/architecture.zh-TW.png" alt="little-ocr 架構總覽圖：頂部為從輸入影像經 ocr-det 文字偵測與 ocr-infer 字元辨識的 CPU 推論管線，中部為 .ldet、.locr 與 .q8pack 本機二進位產物，底部為從 ocr-render 字形合成到 ocr-train 與 little-vk 的原生 Vulkan 1.3 訓練管線。" width="860"></p>

### 模型寬度

| 架構 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` 大小（`t2` / `q8`） |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

### 發行版 [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) 體積與吞吐

| 指標 | 數值 |
| :--- | :--- |
| 磁碟佔用（`.locr` + `.q8pack`） | **`3.76 MiB`**（含 `.ldet` 與行上下文配接器共 `3.91 MiB`） |
| 推論記憶體（`ocr-infer`） | **`~3.61 MB`** |
| 詞彙覆蓋 | **`10,084`** 類 CJK、假名、標點與 ASCII |
| 辨識吞吐（CPU AVX2，`little-gemm`） | **`~264–277 ch/s`** |
| 偵測延遲（`ocr-det`，`.ldet` @ `640×360` CPU） | **`48.8 ms`** |
| Vulkan 1.3 訓練吞吐（`little-vk`，RX 6600） | **`~2,180–2,430 smp/s`** |

## 可重現評測

使用本機字型產生內建的 1,500 筆 5 領域合成評測池並在 CPU 上直接評測，也可將 `--dir` 指向任意自訂標註資料集目錄：

```bash
# 1. 產生 1,500 筆 5 領域評測池（每領域 300 筆）
native/target/release/little-ocr gen-mixed-bench \
  --out bench_pool \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts

# 2. 在 CPU 上評測輪換抽取的 300 筆樣本（或將 --dir 指向自有資料集）
native/target/release/little-ocr bench \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --dir bench_pool \
  --sample 300
```

| 領域 | 評測範圍 |
| :--- | :--- |
| `kanken` | 漢字檢定分級詞組（10 級至 1 級） |
| `wiki` | 分級日文與中文百科文本 |
| `aozora` | 青空文庫文學散文與舊字體文本 |
| `vn` | 視覺小說對話框、描邊與多樣背景 |
| `hard` | 直排、傾斜、低對比度與壓力排版文本 |

### 偵測與辨識範例

<p align="center"><img src="docs/samples_showcase.png" alt="little-ocr 涵蓋五個評測領域（kanken、wiki、aozora、vn、hard）的端對端偵測與辨識範例，展示 ocr-det 偵測框與 ocr-infer 100% 精確辨識輸出。" width="860"></p>

基於公開 Steam 商店視覺小說截圖的真實端對端偵測與辨識結果（CPU 執行 `ocr-det` + `ocr-infer`）：

<p align="center"><img src="docs/vn_real_showcase.png" alt="little-ocr 在日文、簡體中文與繁體中文公開 Steam 視覺小說截圖上的真實偵測框與 100% 精確辨識輸出範例。" width="860"></p>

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

### 2. 執行工作區測試

```bash
cd native && cargo test --release --workspace
```

Cargo 會執行工作區的單元測試與整合測試套件。

### 3. 從影像讀取文字

```bash
native/target/release/little-ocr read image.png \
  --det det_q8.ldet \
  --locr model.locr \
  --q8pack pack.q8pack
```

當 `model.locr` 同目錄下存在 `context_adapter.bin`（或 `context_adapter_v2.bin`）時，`little-ocr read` 會預設自動載入（可傳 `--no-context-adapter` 停用、`--json` 輸出結構化 JSON，或 `--overlay out.png` 繪製 `#e0679a` 偵測框）。

## 工作區與 API

### 原生 Rust crate（`native/Cargo.toml`）

| Crate | 功能說明 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`fp32` / `t2` / `q8`）、`.q8pack` 與 `TaxonomyRegistry` 的二進位讀寫解析函式庫。 |
| `ocr-ffi` | 面向 `little_gemm.dll` / `liblittle_gemm.so` 的執行期驗證動態 FFI。 |
| `ocr-det` | 原生 `.ldet` Q8 MobileNet-FPN 文字偵測器，支援動態寬高比分塊（`detect_tiled`）與多邊形遮罩裁剪。 |
| `ocr-infer` | `StandaloneRecogniser` CPU 推論執行期，支援 AVX2 行級批次推論（`~264–277 ch/s`，`~3.61 MB` 記憶體）與日文連續性先驗。 |
| `ocr-render` | 基於 `ab_glyph` + `rayon` 的即時字形與場景算繪器，用於訓練與評測集產生。 |
| `ocr-train` | 原生 `Nano-Wide` 訓練器，支援 Vulkan 1.3（`little-vk`）、Q8/T2 STE QAT、Model EMA 與非對稱 KL 蒸餾。 |
| `ocr-cli` | 單一原生 CLI 二進位檔 `little-ocr`，提供 `read`、`train`、`bench`、`gen-mixed-bench` 與 `export` 子命令。 |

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

執行工作區測試套件：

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
