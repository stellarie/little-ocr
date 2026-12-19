<div align="center">

# ♡ little-ocr ♡

**不依賴 PyTorch、可在 CPU 上執行的輕量級三值化泛中日韓字元辨識器~**

[English](README.md) | [简体中文](README.zh-CN.md) | 繁體中文 | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## 這是什麼？

`little-ocr` 是一款針對泛中日韓漢字、假名與古籍字體設計的精巧型單字 OCR 引擎。

- **主幹網路（`.locr`）**：`v2 Nano` 三值化視覺編碼器（`32x32` 灰階輸入 -> `6x6` 步幅 4 填充 1 重疊分塊 -> 4 層 RMSNorm/Attention/SwiGLU 且末層僅保留 CLS -> 128 維 L2 CosFace 向量）。
- **原型包（`.q8pack`）**：解耦的 `q8` 餘弦原型表（`136 B/prototype`），免重新訓練即可熱替換或擴充零樣本字元。

在 Python 中載入一個 `.locr` 主幹與一個或多個 `.q8pack` 檔案，即可在 CPU 上以毫秒級延遲取得 top-k 字元預測。

## 實測數據 (´ ˘ `)

以下數據皆來自 `runs/v2_nano_3200` 中經驗證的 3,200 類 `v2 Nano` 模型於 CPU（`little_gemm`）的實測結果。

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

## 設定

| 參數 | 位置 | 預設值 |
| :--- | :--- | :--- |
| `cache_size` | `StandaloneRecogniser.__init__` | `256` |
| `use_little_gemm` | `StandaloneRecogniser.__init__` | `True` |
| `q8_chunk_size` | `StandaloneRecogniser.__init__` | `1024` |
| `--jepa-lambda` | `train_full.py` / `shootout.py` | `0.0` |
| `--jepa-mask-ratio` | `train_full.py` / `shootout.py` | `0.25` |
| `--jepa-cross-view` / `--no-jepa-cross-view` | `train_full.py` / `shootout.py` | `True` |

## 開發 (｀ω´)ゞ

執行完整測試套件：

```bash
python -m pytest tests/ -v
```

訓練並匯出 `v2 Nano` 主幹網路與 `.q8pack` 原型表：

```bash
python -m little_ocr.v2.train_full --arch nano --classes 3200 --out-dir runs/v2_nano_3200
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
