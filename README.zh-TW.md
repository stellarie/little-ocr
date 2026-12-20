<div align="center">

# ♡ little-ocr ♡

**不依賴 PyTorch、可在 CPU 上執行的輕量級三值化泛中日韓字元辨識器~**

[English](README.md) | [简体中文](README.zh-CN.md) | 繁體中文 | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## 這是什麼？

`little-ocr` 是一款針對泛中日韓漢字、假名、英數字與古籍字體設計的精巧型單字 OCR 引擎。

- **主幹網路（`.locr`）**：三值化視覺編碼器（`32x32` 灰階輸入 -> `6x6` 步幅 4 填充 1 重疊分塊 -> 4 層 RMSNorm/Attention/SwiGLU 且末層僅保留 CLS -> 128 維 L2 CosFace 向量），提供 `nano`、`nano_wide` 與 `base` 三種寬度設定。
- **模組化原型包（`.q8pack`）**：解耦的 `q8` 餘弦原型表（`136 B/prototype`），可依需求切分為獨立原型包（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`），支援單獨載入、組合載入或免重新訓練擴充零樣本字元。

在 Python 中載入一個 `.locr` 主幹與一個或多個 `.q8pack` 檔案，即可在 CPU 上以毫秒級延遲取得 top-k 字元預測。

### 模型架構

| 架構 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` 大小 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` |
| `base` | `256` | `8` | `512` | `128` | — |

## 實測數據 (´ ˘ `)

以下數據皆來自 `StandaloneRecogniser` 搭配 `little_gemm.dll` 於 CPU 的實測結果。`predict_topk` 快速路徑（`np.argpartition`、預先快取 `ws_u16` 與向量化 `as_strided` 分塊）將 10,000 原型的 CPU 延遲從 `11.80 ms` 降至 **`2.72 ms/char` p50**（`2.85 ms` p95），加速 **4.33×**。

### `nano_wide` 泛中日韓與課程學習實測

訓練採用 41 種 CJK 字型（含 Noto Sans/Serif SC & TC、BIZ UDMincho、Shippori Mincho 與行書/草書）、8 組高混淆字對，以及半透明 VN 對話框與 14–18 px 低解析度/JPEG 資料增強（`render.py`）。

| 執行設定 | 類別數與範圍 | Top-1（fp32 / q8） | CPU p50（`little_gemm`） | 常駐記憶體 | 磁碟佔用 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `v2_nano_wide_3200` | 3,200 類（33 種 CJK 字型含明朝/行書 + 14–18 px 低解析度/JPEG） | `96.56%` / `96.06%`（`0.185` q8 loss） | `4.79 ms` | `1.52 MiB` | `1.31 MiB` |
| `v2_nano_wide_10k_playbook` | 10,000 泛中日韓類別（41 種 CJK 字型 + 8 組高混淆字對 + VN 對話框增強） | `96.49%`（`0.306` loss） / `94.58%`（`96.35%` JP 3.2k 核心） | `2.72 ms`（`2.85 ms` p95） | `2.42 MiB`（`jp_core` 為 `1.51 MiB`） | `2.71 MiB` |
| `v2_nano_wide_10k_alphanum` | 10,195 類（含 +195 ASCII/全形英數字與 CJK 標點） | `94.79%` / `89.65%` | `10.31 ms` | `2.45 MiB` | — |

### 多類別與真實 VN 端對端評測（`v2_nano_wide_10k_playbook`）

| 評測項目 | 範圍與裁切方式 | 實測結果 |
| :--- | :--- | :--- |
| 416 張多類別總計 | 行相對 26/32 em-box 裁切 | `95.06%` |
| `kanken` | 印刷漢字子集 | `99.04%` |
| `articles_graded` / `zh_sc_tc` | 分級文章與簡繁中文文字 | `96.76%` / `95.47%` |
| `orientations` | 橫排與直排文字 | `96.60%` |
| `vn_scenes` / HD | 視覺小說場景（全部 / 高畫質） | `91.52%` / `98.18%` |
| 真實 VN 端對端（`little-det` + `little-ocr` 10k） | 51 張日/中 Steam VN 截圖，有界擴展 | `99.8 ms` 均值/對話框（`31.1 ms` `det` + `68.6 ms` `rec`） |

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
- 選用：`little_gemm.dll` 原生 C 加速函式庫（未安裝時自動降級為分塊 NumPy）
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

`little_ocr.v2.runtime.StandaloneRecogniser` 零 PyTorch 依賴執行推論，支援選用 `little_gemm.dll` FFI 與有界 LRU 切片快取。

| 方法 | 功能說明 |
| :--- | :--- |
| `encode(cell_u8, *, bypass_cache=False)` | 將 `32x32` `uint8` 灰階切片編碼為 128 維 L2 正規化 `float32` 向量。 |
| `predict_topk(cell_u8, top_k=5, *, bypass_cache=False)` | 對所有已載入的 `.q8pack` 原型計分，以最大值彙總回傳 top-k 字元。 |
| `memory_footprint_bytes()` | 回傳主幹權重、原型表與暫存緩衝區的常駐記憶體位元組明細。 |
| `benchmark(iters=100, warmup=10)` | 於合成切片上量測 CPU p50/p95 毫秒級延遲。 |
| `clear_cache()` | 清除有界 LRU 向量快取與 top-k 預測快取。 |

### 使用範例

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

## 設定

| 參數 | 位置 | 預設值 |
| :--- | :--- | :--- |
| `cache_size` | `StandaloneRecogniser.__init__` | `256` |
| `use_little_gemm` | `StandaloneRecogniser.__init__` | `True` |
| `q8_chunk_size` | `StandaloneRecogniser.__init__` | `1024` |
| `--arch` | `train_full.py`（`nano`、`nano_wide`、`base`） | `nano` |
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

透過課程學習將 3,200 類模型擴展至 10,000 泛中日韓類別，並匯出模組化 `.q8pack`：

```bash
python -m little_ocr.v2.curriculum --base-dir runs/v2_nano_wide_3200 --target-classes 10000 --qat-distill --modular-packs --out-dir runs/v2_nano_wide_10k_playbook
```

從既有執行目錄匯出可選模組化 `.q8pack` 切片（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）：

```bash
python -m little_ocr.v2.export --run-dir runs/v2_nano_wide_10k_playbook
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
