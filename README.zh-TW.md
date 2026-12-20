<div align="center">

# ♡ little-ocr ♡

**不依賴 PyTorch、可在 CPU 上執行的輕量級三值化與 `q8` 泛中日韓字元辨識器~**

[English](README.md) | [简体中文](README.zh-CN.md) | 繁體中文 | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## 這是什麼？

`little-ocr` 是一款針對泛中日韓漢字、假名、英數字與古籍字體設計的精巧型單字 OCR 引擎與文字偵測器。

- **主幹網路（`.locr`）**：視覺編碼器（`32x32` 灰階輸入 -> `6x6` 步幅 4 填充 1 重疊分塊 -> 4 層 RMSNorm/Attention/SwiGLU 且末層僅保留 CLS -> 128 維 L2 CosFace 向量），支援三值化（`t2`）與 `q8`（`little_q8_gemm`）兩種量化模式，提供 `nano`、`nano_wide` 與 `base` 三種寬度設定。
- **模組化原型包（`.q8pack`）**：解耦的 `q8` 餘弦原型表（`136 B/prototype`），可依需求切分為獨立原型包（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`），支援單獨載入、組合載入或免重新訓練擴充零樣本字元。
- **文字偵測器（`.ldet`）**：`det_nano_q8_v2`（`86.8 KB` `.ldet`），具備振假名感知行卷積核與動漫/VN/UI 難負樣本訓練（`0.0000` 難負樣本誤報率）。
- **原生 Rust crate（`native/`）**：`ocr-formats`（`.locr` `t2`/`q8` + `.q8pack`）、`ocr-infer`（與 Python 數值一致性約 `~1e-7`）以及 `ocr-render`（基於 Rayon 的即時字形算繪器，達 `16,000` 字形/秒）。

在 Python 或 Rust 中載入一個 `.locr` 主幹與一個或多個 `.q8pack` 檔案，即可在 CPU 上以毫秒級延遲取得 top-k 字元預測。

### 模型架構

| 架構 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` 大小（`t2` / `q8`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## 實測數據 (´ ˘ `)

以下數據皆來自 `StandaloneRecogniser` 搭配 `little_gemm.dll` / `little_q8_gemm` 於 CPU 的實測結果。新一代冠軍模型 **`v2_nano_wide_10k_q8`**（`10,084` 泛中日韓 + VN 標點/英數字類別）於未見字型驗證集（`37` 種字型共 `30,252` 樣本）取得 **`97.03%`** fp32（`0.367` loss）/ **`96.81%`** q8（`0.500` loss，僅降 `-0.22%`），同時磁碟佔用僅 **`3.93 MB`**（`1.75 MB` `.locr` + `2.18 MB` `pan_cjk.q8pack`，`<= 5 MB`），常駐記憶體僅 **`3.62 MB`**（`< 5 MB`）。

### `nano_wide` 泛中日韓與課程學習實測

訓練採用多種 CJK 字型（含 Noto Sans/Serif SC & TC、BIZ UDMincho、Shippori Mincho 與行書/草書）、高混淆字對，以及半透明 VN 對話框與 14–18 px 低解析度/JPEG 資料增強（`render.py`）。

| 執行設定 | 類別數與範圍 | Top-1（fp32 / q8） | CPU p50 | 常駐記憶體 | 磁碟佔用 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`v2_nano_wide_10k_q8`** | **10,084 泛中日韓 + VN 標點/英數字（`quant_mode="q8"`，37 種未見字型驗證）** | **`97.03%`**（`0.367` loss） / **`96.81%`**（`0.500` loss，`-0.22%`） | **`3.10 ms`** | **`3.62 MB`** | **`3.93 MB`**（`1.75 MB` `.locr` + `2.18 MB` `.q8pack`） |
| `v2_nano_wide_10k_playbook` | 10,000 泛中日韓類別（`t2`，41 種 CJK 字型 + 8 組高混淆字對 + VN 對話框增強） | `96.49%`（`0.306` loss） / `94.58%`（`96.35%` JP 3.2k 核心） | `2.72 ms`（`2.85 ms` p95） | `2.42 MiB`（`jp_core` 為 `1.51 MiB`） | `2.71 MiB` |
| `v2_nano_wide_3200` | 3,200 類（`t2`，33 種 CJK 字型含明朝/行書 + 14–18 px 低解析度/JPEG） | `96.56%` / `96.06%`（`0.185` q8 loss） | `4.79 ms` | `1.52 MiB` | `1.31 MiB` |

### 416 張多類別評測與偵測器（`v2_nano_wide_10k_q8`，`7,192` 字）

| 評測項目 | 範圍與裁切方式 | 實測結果 |
| :--- | :--- | :--- |
| 416 張多類別總計 | `7,192` 字，CPU `3.10 ms/char` p50 | **`97.22%`** 字元 / **`72.84%`** 整行精確 |
| `kanken` | 印刷漢字子集 | **`99.04%`** 字元 / **`97.12%`** 整行精確 |
| `orientations` | 橫排、直排與傾斜文字 | **`98.45%`** 字元 / **`84.62%`** 整行精確（`tilted` `99.45%` / `96.15%`） |
| `articles_graded` | 分級文章 | **`98.01%`** 字元 / **`66.35%`** 整行精確 |
| `vn_scenes` | 視覺小說場景（`hd_pastel` / `lowres_crop`） | **`95.29%`** 字元（`hd_pastel` `98.68%`，`lowres_crop` `90.58%`） |
| 偵測器（`det_nano_q8_v2`） | 振假名感知行卷積核 + 動漫/VN/UI 難負樣本 | `86.8 KB` `.ldet`，**`0.0000`** 難負樣本誤報率 |

### `nano` 基線與零樣本實測（`runs/v2_nano_3200`）

| 指標 | 實測值 |
| :--- | :--- |
| 磁碟佔用（3,200 類） | `925.8 KB`（`235.5 KB` `.locr` + `690.3 KB` `.q8pack`） |
| 常駐記憶體（3,200 類） | `0.99 MB` |
| CPU p50 延遲（`little_gemm`） | `3.95 ms`–`5.21 ms` |
| 4 種未見現代 CJK 字型 Top-1 | `81.04%` |
| 未見 `glyph-atlas-kanji` 古籍書籍 Top-1 | `51.56%` |
| `kmnist` 測試集 Top-1（`q8` 精度降幅 `<= 0.01pp`） | `73.29%` |
| 1,000 個零樣本未見 CJK 原型（Top-1 / Top-5） | `51.00%` / `63.70%` |
| 10,000 原型即時 CPU p50 延遲 | `10.03 ms`（`1.90 MB` 常駐記憶體） |

## 系統需求

- Python `>= 3.11`
- `numpy`、`pillow >= 13`、`fonttools`、`pyarrow`
- 選用：`little_gemm.dll` / `little_q8_gemm` 原生 C 加速函式庫（未安裝時自動降級為分塊 NumPy）
- 選用：Rust 工具鏈，用於建置 `native/` crate（`ocr-formats`、`ocr-infer`、`ocr-render`）
- 選用：`torch`（僅供訓練與 QAT 匯出使用，推論無需安裝）

## 安裝

### 1. 安裝套件

```bash
pip install -e .
```

Pip 會以可編輯模式安裝 `little-ocr` 及其核心執行期依賴。

### 2. 執行測試套件

```bash
python -m pytest tests/ -v
```

Pytest 會執行 v2 資料、模型、匯出與獨立執行期測試並回報全數通過。

## API

`little_ocr.v2.runtime.StandaloneRecogniser` 零 PyTorch 依賴執行推論，支援選用原生 GEMM FFI 與有界 LRU 切片快取。

| 方法 | 功能說明 |
| :--- | :--- |
| `encode(cell_u8, *, bypass_cache=False)` | 將 `32x32` `uint8` 灰階切片編碼為 128 維 L2 正規化 `float32` 向量。 |
| `predict_topk(cell_u8, top_k=5, *, bypass_cache=False)` | 對所有已載入的 `.q8pack` 原型計分，以最大值彙總回傳 top-k 字元。 |
| `memory_footprint_bytes()` | 回傳主幹權重、原型表與暫存緩衝區的常駐記憶體位元組明細。 |
| `benchmark(iters=100, warmup=10)` | 於合成切片上量測 CPU p50/p95 毫秒級延遲。 |
| `clear_cache()` | 清除有界 LRU 向量快取與 top-k 預測快取。 |

### 原生 Rust crate（`native/`）

| Crate | 功能說明 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`t2` / `q8`）主幹與 `.q8pack` 原型表的二進位讀寫解析函式庫。 |
| `ocr-infer` | 零依賴 Rust CPU 推論執行期，與 Python 維持約 `~1e-7` 數值一致性。 |
| `ocr-render` | 基於 Rayon 的即時字形算繪器，供訓練與評測使用可達 `16,000` 字形/秒。 |

### 使用範例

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

## 設定

| 參數 | 位置 | 預設值 |
| :--- | :--- | :--- |
| `cache_size` | `StandaloneRecogniser.__init__` | `256` |
| `use_little_gemm` | `StandaloneRecogniser.__init__` | `True` |
| `q8_chunk_size` | `StandaloneRecogniser.__init__` | `1024` |
| `--arch` | `train_full.py`（`nano`、`nano_wide`、`base`） | `nano` |
| `--quant-mode` | `curriculum.py`（`t2`、`q8`） | `t2` |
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

## 開發 (｀ω´)ゞ

執行完整測試套件：

```bash
python -m pytest tests/ -v
```

使用 QAT 蒸餾訓練並匯出 `nano_wide` 3,200 類主幹網路：

```bash
python -m little_ocr.v2.train_full --arch nano_wide --classes 3200 --qat-distill --out-dir runs/v2_nano_wide_3200
```

透過課程學習將 3,200 類模型以 `q8` 模式擴展至 10,084 泛中日韓 + VN 標點/英數字類別，並匯出模組化 `.q8pack`：

```bash
python -m little_ocr.v2.curriculum --base-dir runs/v2_nano_wide_3200 --target-classes 10000 --quant-mode q8 --vn-punct-alphanum --qat-distill --modular-packs --out-dir runs/v2_nano_wide_10k_q8
```

從既有執行目錄匯出可選模組化 `.q8pack` 切片（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）：

```bash
python -m little_ocr.v2.export --run-dir runs/v2_nano_wide_10k_q8
```

啟用選用的 JEPA 輔助損失（遮罩與跨視角餘弦潛在空間預測，零推論與匯出開銷）：

```bash
python -m little_ocr.v2.train_full --arch nano --classes 3200 --jepa-lambda 0.5 --jepa-mask-ratio 0.25 --out-dir runs/v2_nano_3200_jepa
```

鑄造 1,000 個零樣本 CJK 原型並於 CPU 壓測 10,000 原型延遲：

```bash
python -m little_ocr.v2.mint_pack
```

## 授權條款

MIT © stellarie. 用 ♡ 製作 (≧∀≦)
