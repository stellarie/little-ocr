<div align="center">

# ♡ little-ocr ♡

**PyTorch なし・CPU で動く、超軽量な 3 値化・`q8` パン CJK 文字認識エンジン~**

[English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | 日本語

`little-ocr` (≧∀≦)

</div>

## これは何？

`little-ocr` は、パン CJK 漢字・仮名・英数字・古籍文字向けのコンパクトな 1 文字 OCR エンジンおよびテキスト検出器です。

- **バックボーン（`.locr`）**: ビジョンエンコーダー（`32x32` グレースケール -> `6x6` ストライド 4・パディング 1 の重複パッチ -> 4 層 RMSNorm/Attention/SwiGLU（最終ブロックは CLS のみ）-> 128 次元 L2 CosFace 埋め込み）です。3 値化（`t2`）と `q8`（`little_q8_gemm`）の両量子化モードに対応し、`nano`、`nano_wide`、`base` の 3 構成を用意しています。
- **モジュラープロトタイプパック（`.q8pack`）**: 分離型の `q8` コサインプロトタイプテーブル（`136 B/prototype`）です。選択可能なパック（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）へ分割でき、単体読み込み・複数併用・再学習なしのゼロショット追加に対応します。
- **テキスト検出器（`.ldet`）**: `det_nano_q8_v2`（`86.8 KB` `.ldet`）は、ふりがな対応行カーネルとアニメ/VN/UI ハードネガティブ学習を備えています（ハードネガティブ誤検出率 `0.0000`）。
- **ネイティブ Rust クレート（`native/`）**: `ocr-formats`（`.locr` `t2`/`q8` + `.q8pack`）、`ocr-infer`（Python と `~1e-7` の数値一致）、`ocr-render`（`16,000` グリフ/秒のオンザフライ Rayon レンダラー）を提供します。

Python または Rust で `.locr` バックボーンと 1 つ以上の `.q8pack` ファイルを読み込むだけで、CPU 上にてミリ秒単位で top-k 文字予測を取得できます。

### アーキテクチャ

| 構成 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` サイズ（`t2` / `q8`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## 実測データ (´ ˘ `)

以下の数値はすべて、`little_gemm.dll` / `little_q8_gemm` を使用した CPU 上での `StandaloneRecogniser` 検証結果です。新チャンピオン **`v2_nano_wide_10k_q8`**（`10,084` パン CJK + VN 句読点/英数字クラス）は、未知フォント検証（`37` フォント・`30,252` サンプル）で **`97.03%`** fp32（`0.367` loss）/ **`96.81%`** q8（`0.500` loss、`-0.22%` 低下）を達成し、ディスク容量 **`3.93 MB`**（`1.75 MB` `.locr` + `2.18 MB` `pan_cjk.q8pack`、`<= 5 MB`）、常駐メモリ **`3.62 MB`**（`< 5 MB`）に収まります。

### `nano_wide` パン CJK・カリキュラム学習の検証結果

学習には多様な CJK フォント（Noto Sans/Serif SC & TC、BIZ UDMincho、Shippori Mincho、行書・草書を含む）、難混同ペア、半透明 VN ウィンドウ＋14–18 px 低解像度/JPEG データ拡張（`render.py`）を使用しています。

| 実行 | クラス数と範囲 | Top-1（fp32 / q8） | CPU p50 | 常駐メモリ | ディスク容量 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`v2_nano_wide_10k_q8`** | **10,084 パン CJK + VN 句読点/英数字（`quant_mode="q8"`、未知 37 フォント検証）** | **`97.03%`**（`0.367` loss） / **`96.81%`**（`0.500` loss、`-0.22%`） | **`3.10 ms`** | **`3.62 MB`** | **`3.93 MB`**（`1.75 MB` `.locr` + `2.18 MB` `.q8pack`） |
| `v2_nano_wide_10k_playbook` | 10,000 パン CJK クラス（`t2`、41 CJK フォント＋8 組の難混同ペア＋VN 拡張） | `96.49%`（`0.306` loss） / `94.58%`（`96.35%` JP 3.2k コア） | `2.72 ms`（`2.85 ms` p95） | `2.42 MiB`（`jp_core` 時 `1.51 MiB`） | `2.71 MiB` |
| `v2_nano_wide_3200` | 3,200 クラス（`t2`、明朝・行書を含む 33 CJK フォント＋14–18 px 低解像度/JPEG） | `96.56%` / `96.06%`（`0.185` q8 loss） | `4.79 ms` | `1.52 MiB` | `1.31 MiB` |

### 416 枚マルチカテゴリ評価と検出器（`v2_nano_wide_10k_q8`、`7,192` 文字）

| 評価項目 | 対象・フレーミング | 実測結果 |
| :--- | :--- | :--- |
| 416 枚マルチカテゴリ全体 | `7,192` 文字、CPU `3.10 ms/char` p50 | **`97.22%`** 文字 / **`72.84%`** 行完全一致 |
| `kanken` | 印刷漢字サブセット | **`99.04%`** 文字 / **`97.12%`** 行完全一致 |
| `orientations` | 横書き・縦書き・傾斜テキスト | **`98.45%`** 文字 / **`84.62%`** 行完全一致（`tilted` `99.45%` / `96.15%`） |
| `articles_graded` | 段階別記事 | **`98.01%`** 文字 / **`66.35%`** 行完全一致 |
| `vn_scenes` | ビジュアルノベルシーン（`hd_pastel` / `lowres_crop`） | **`95.29%`** 文字（`hd_pastel` `98.68%`、`lowres_crop` `90.58%`） |
| 検出器（`det_nano_q8_v2`） | ふりがな対応行カーネル＋アニメ/VN/UI ハードネガティブ | `86.8 KB` `.ldet`、ハードネガティブ誤検出率 **`0.0000`** |

### `nano` ベースラインとゼロショット（`runs/v2_nano_3200`）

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
- 任意: ネイティブ C 高速化用の `little_gemm.dll` / `little_q8_gemm`（未導入時はチャンク化 NumPy に自動フォールバックします）
- 任意: `native/` クレート（`ocr-formats`、`ocr-infer`、`ocr-render`）用の Rust ツールチェーン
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

`little_ocr.v2.runtime.StandaloneRecogniser` は、PyTorch 依存なし・任意のネイティブ GEMM FFI・サイズ制限付き LRU クロップキャッシュで推論を実行します。

| メソッド | 概要 |
| :--- | :--- |
| `encode(cell_u8, *, bypass_cache=False)` | `32x32` の `uint8` グレースケール画像を 128 次元 L2 正規化 `float32` 埋め込みへエンコード |
| `predict_topk(cell_u8, top_k=5, *, bypass_cache=False)` | 読み込み済みの全 `.q8pack` プロトタイプをスコアリングし、最大値集約で top-k 文字を返却 |
| `memory_footprint_bytes()` | 常駐バックボーン・プロトタイプ・スクラッチバッファのバイト数内訳を返却 |
| `benchmark(iters=100, warmup=10)` | 合成クロップ上で p50/p95 CPU レイテンシ（ミリ秒）を計測 |
| `clear_cache()` | サイズ制限付き LRU 埋め込みキャッシュおよび top-k 予測キャッシュをクリア |

### ネイティブ Rust クレート（`native/`）

| クレート | 概要 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`t2` / `q8`）バックボーンおよび `.q8pack` プロトタイプテーブルのバイナリ読み書きライブラリ |
| `ocr-infer` | Python と約 `~1e-7` の数値一致を実現する依存ゼロの Rust CPU 推論ランタイム |
| `ocr-render` | 学習・評価向けに `16,000` グリフ/秒で動作するオンザフライ Rayon グリフレンダラー |

### 使用例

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

| 設定 | 場所 | デフォルト |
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

## 開発 (｀ω´)ゞ

全テストスイートを実行します：

```bash
python -m pytest tests/ -v
```

QAT 蒸留を有効にして `nano_wide` 3,200 クラスバックボーンを学習・エクスポートします：

```bash
python -m little_ocr.v2.train_full --arch nano_wide --classes 3200 --qat-distill --out-dir runs/v2_nano_wide_3200
```

カリキュラム学習で 3,200 クラスから 10,084 パン CJK + VN 句読点/英数字クラスへ `q8` モードで拡張し、モジュラー `.q8pack` をエクスポートします：

```bash
python -m little_ocr.v2.curriculum --base-dir runs/v2_nano_wide_3200 --target-classes 10000 --quant-mode q8 --vn-punct-alphanum --qat-distill --modular-packs --out-dir runs/v2_nano_wide_10k_q8
```

既存の実行ディレクトリから選択可能なモジュラー `.q8pack`（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）をエクスポートします：

```bash
python -m little_ocr.v2.export --run-dir runs/v2_nano_wide_10k_q8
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
