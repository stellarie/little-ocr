<div align="center">

# ♡ little-ocr ♡

**PyTorch なし・CPU で動く、超軽量な 3 値化パン CJK 文字認識エンジン~**

[English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | 日本語

`little-ocr` (≧∀≦)

</div>

## これは何？

`little-ocr` は、パン CJK 漢字・仮名・古籍文字向けのコンパクトな 1 文字 OCR エンジンです。

- **バックボーン（`.locr`）**: `v2 Nano` 3 値化ビジョンエンコーダー（`32x32` グレースケール -> `6x6` ストライド 4・パディング 1 の重複パッチ -> 4 層 RMSNorm/Attention/SwiGLU（最終ブロックは CLS のみ）-> 128 次元 L2 CosFace 埋め込み）です。
- **プロトタイプパック（`.q8pack`）**: 分離型の `q8` コサインプロトタイプテーブル（`136 B/prototype`）です。再学習なしでホットスワップやゼロショット文字の追加ができます。

Python で `.locr` バックボーンと 1 つ以上の `.q8pack` ファイルを読み込むだけで、CPU 上にてミリ秒単位で top-k 文字予測を取得できます。

## 実測データ (´ ˘ `)

以下の数値はすべて、`little_gemm` を使用した CPU 上での検証済み 3,200 クラス `v2 Nano` 実行（`runs/v2_nano_3200`）に基づくものです。

| 指標 | 実測値 |
| :--- | :--- |
| ディスク容量（3,200 クラス） | `925.8 KB`（`235.5 KB` `.locr` + `690.3 KB` `.q8pack`） |
| 常駐メモリ（3,200 クラス） | `0.99 MB` |
| CPU p50 レイテンシ（`little_gemm`） | `3.95 ms`–`5.21 ms` |
| 未知の現代 CJK フォント 4 種での Top-1 | `81.04%` |
| 未知の `glyph-atlas-kanji` 古籍での Top-1 | `51.56%` |
| `kmnist` テストでの Top-1（`q8` 低下 `<= 0.01pp`） | `73.29%` |
| ゼロショット未知 CJK プロトタイプ 1,000 件（top-1 / top-5） | `51.00%` / `63.70%` |
| 10,000 プロトタイプ時の実測 CPU p50 レイテンシ | `10.03 ms`（常駐メモリ `1.90 MB`） |

## 動作要件

- Python `>= 3.11`
- `numpy`、`pillow >= 13`、`fonttools`、`pyarrow`
- 任意: ネイティブ C 高速化用の `little_gemm.dll`（未導入時はチャンク化 NumPy に自動フォールバックします）
- 任意: `torch`（学習と QAT エクスポート専用。推論には不要です）

## インストール

### 1. パッケージのインストール

```bash
pip install -e .
```

Pip が `little-ocr` を編集可能モードで、コアのランタイム依存パッケージとともにインストールします。

### 2. テストスイートの確認

```bash
python -m pytest tests/ -v
```

Pytest が v2 のデータ・モデル・エクスポート・スタンドアロンランタイムの各テストを実行し、全件パスを報告します。

## API

`little_ocr.v2.runtime.StandaloneRecogniser` は、PyTorch 依存なし・任意の `little_gemm.dll` FFI・サイズ制限付き LRU クロップキャッシュで推論を実行します。

| メソッド | 概要 |
| :--- | :--- |
| `encode(cell_u8, *, bypass_cache=False)` | `32x32` の `uint8` グレースケール画像を 128 次元 L2 正規化 `float32` 埋め込みへエンコード |
| `predict_topk(cell_u8, top_k=5, *, bypass_cache=False)` | 読み込み済みの全 `.q8pack` プロトタイプをスコアリングし、最大値集約で top-k 文字を返却 |
| `memory_footprint_bytes()` | 常駐バックボーン・プロトタイプ・スクラッチバッファのバイト数内訳を返却 |
| `benchmark(iters=100, warmup=10)` | 合成クロップ上で p50/p95 CPU レイテンシ（ミリ秒）を計測 |
| `clear_cache()` | サイズ制限付き LRU 埋め込みキャッシュおよび top-k 予測キャッシュをクリア |

### 使用例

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

| 設定 | 場所 | デフォルト |
| :--- | :--- | :--- |
| `cache_size` | `StandaloneRecogniser.__init__` | `256` |
| `use_little_gemm` | `StandaloneRecogniser.__init__` | `True` |
| `q8_chunk_size` | `StandaloneRecogniser.__init__` | `1024` |
| `--jepa-lambda` | `train_full.py` / `shootout.py` | `0.0` |
| `--jepa-mask-ratio` | `train_full.py` / `shootout.py` | `0.25` |
| `--jepa-cross-view` / `--no-jepa-cross-view` | `train_full.py` / `shootout.py` | `True` |

## 開発 (｀ω´)ゞ

全テストスイートを実行します：

```bash
python -m pytest tests/ -v
```

`v2 Nano` バックボーンと `.q8pack` プロトタイプテーブルを学習・エクスポートします：

```bash
python -m little_ocr.v2.train_full --arch nano --classes 3200 --out-dir runs/v2_nano_3200
```

オプトインの JEPA 補助損失（マスク＋クロスビューのコサイン潜在予測、推論・エクスポートのオーバーヘッドはゼロ）を有効にして学習します：

```bash
python -m little_ocr.v2.train_full --arch nano --classes 3200 --jepa-lambda 0.5 --jepa-mask-ratio 0.25 --out-dir runs/v2_nano_3200_jepa
```

ゼロショット CJK プロトタイプ 1,000 件を生成し、CPU 上で 10,000 プロトタイプをベンチマークします：

```bash
python -m little_ocr.v2.mint_pack
```

## ライセンス

MIT © stellarie. Made with ♡ (≧∀≦)