<div align="center">

# ♡ little-ocr ♡

**100% ネイティブ・Python ゼロの Rust 製パン CJK 文字認識・学習エンジン（CPU 動作）~**

[English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | 日本語

`little-ocr` (≧∀≦)

</div>

## これは何？

`little-ocr` は、パン CJK 漢字・仮名・句読点・ASCII 向けの 100% ネイティブ Rust 製 1 文字 OCR エンジンおよび学習器です。Python や PyTorch への依存は一切ありません。

> Python コード（`little_ocr/`、`tests/`、`pyproject.toml`）はすべて削除されました。以前の Python ベースラインは Git タグ `v2-python-baseline-frozen` に凍結されています。

- **バックボーン（`.locr`）**: 4 層 Nano-Wide ViT ビジョンエンコーダー（`32×32` グレースケール -> `8×8` パッチグリッド -> RMSNorm + SwiGLU + 2D 分解 `rel_pos_h`/`rel_pos_w`、最終ブロックは CLS のみ -> 128 次元 L2 CosFace 埋め込み）です。`fp32`・3 値化（`t2`）・`q8` 量子化に対応します。
- **モジュラープロトタイプパック（`.q8pack`）**: `10,084` クラスの CJK・仮名・句読点・ASCII を収めた分離型 `q8` コサインプロトタイプテーブル（`136 B/prototype`）です。選択可能なパック（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）へ分割でき、再学習なしのゼロショット追加にも対応します。
- **ネイティブ Rust ワークスペース（`native/Cargo.toml`）**: `ocr-formats`、`ocr-ffi`、`ocr-infer`、`ocr-render`、`ocr-train`、`ocr-cli` を単一ネイティブバイナリ `little-ocr` としてビルドし、ネイティブ Rust 製 `ocr-det` `.ldet` テキスト検出器と連携します。
- **デバイス常駐 Vulkan 1.3 学習（`little-vk`）**: 純 Rust グリフ・シーンレンダラーと GPU 学習（RX 6600 で `~2,180–2,430 smp/s`）を組み合わせ、Q8/T2 STE QAT・Model EMA・非対称 KL 蒸留に対応します。

単一バイナリ `little-ocr` を実行するか、Rust から `ocr-infer` をリンクするだけで、CPU 上にてミリ秒単位で検出・認識・評価・エクスポート・学習を行えます。

## アーキテクチャ

```text
+-----------------------------------------------------------------------------+
|  1. テキスト検出 (ocr-det, .ldet)                                           |
|     入力画像                                                                |
|       -> 動的アスペクト比タイリング (detect_tiled)                          |
|       -> Q8 MobileNet-FPN (text_prob + line_kernel)                         |
|       -> 包含重複除去 + unclip_box + ポリゴンマスク切り出し                 |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  2. 文字認識 (ocr-infer, .locr + .q8pack)                                   |
|     32x32 パッチ分割 (8x8 グリッド)                                         |
|       -> 4 層 Nano-Wide ViT (hidden=192, heads=6, ffn=384)                  |
|          RMSNorm + SwiGLU + 2D 分解 rel_pos_h / rel_pos_w (最終層は CLS)    |
|       -> L2 正規化 CosFace 検索 vs 10,084 クラス .q8pack (little-gemm AVX2) |
+-----------------------------------------------------------------------------+
                                      ^
                                      : .locr + .q8pack を出力
+-----------------------------------------------------------------------------+
|  3. ネイティブ学習 (ocr-render + ocr-train)                                 |
|     純 Rust グリフ・シーンレンダラー (ocr-render)                           |
|       -> デバイス常駐 Vulkan 1.3 学習 (little-vk)                           |
|       -> Q8/T2 STE QAT + Model EMA + 非対称 KL 蒸留                         |
+-----------------------------------------------------------------------------+
```

### モデル構成

| 構成 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` サイズ（`t2` / `q8`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## モデルサイズと速度 (´ ˘ `)

リリース [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2)（`nano_wide` `.locr` + 10,084 クラス `.q8pack` + ネイティブ `.ldet` 検出器）の実測値です：

| 指標 | 実測値 |
| :--- | :--- |
| リリース | [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) |
| ディスク容量（`.locr` + `.q8pack`） | **`3.76 MiB`** |
| 推論 RAM（`ocr-infer`） | **`~3.61 MB`** |
| 語彙カバレッジ | **`10,084`** クラス（CJK・仮名・句読点・ASCII） |
| 認識スループット（CPU AVX2、`little-gemm`） | **`~264–277 ch/s`** |
| 検出レイテンシ（`ocr-det`、`.ldet` @ `640×360` CPU） | **`48.8 ms`** |
| Vulkan 1.3 学習スループット（`little-vk`、RX 6600） | **`~2,180–2,430 smp/s`** |

## 再現可能な評価

`little-ocr` CLI を使えば、誰でも内蔵の 1,500 件・5 ドメインベンチマーク（`kanken`、`vn`、`hard`、`wiki`、`aozora`）を生成・実行できます：

```bash
# 1. 1,500 件の 5 ドメイン評価プールを生成（各ドメイン 300 件）
native/target/release/little-ocr gen-mixed-bench \
  --out bench_pool \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts

# 2. CPU 上でローテーション抽出 300 件を評価
native/target/release/little-ocr bench \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --dir bench_pool \
  --sample 300
```

全 5 ドメインにおいて、リリース [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) は **98–99%+** の Top-1 文字精度を達成します：

| ドメイン | 対象範囲 | 代表的な Top-1 精度 |
| :--- | :--- | :--- |
| `kanken` | 漢検レベル別の漢字熟語（10 級〜1 級） | `99%+` |
| `wiki` | 難易度別の日本語・中国語百科事典記事 | `99%+` |
| `aozora` | 青空文庫の文学散文・旧字旧仮名遣い | `98–99%` |
| `vn` | ビジュアルノベルの会話枠・縁取り・多様な背景 | `98–99%+` |
| `hard` | 縦書き・傾き・低コントラスト・高負荷レイアウト | `96–98%+` |

## 動作要件

- Rust ツールチェーン（Edition 2021、`cargo`）
- 任意: 実行時検証付きネイティブ C GEMM 高速化用の `little_gemm.dll` / `liblittle_gemm.so`（未導入時は純 Rust へ自動フォールバックします）
- 任意: `little-vk` 学習高速化用の Vulkan 1.3 対応 GPU
- Python 依存ゼロ・PyTorch 依存ゼロ

## インストール

### 1. ネイティブバイナリのビルド

```bash
cd native && cargo build --release -p ocr-cli
```

Cargo がワークスペースをビルドし、単体動作する `native/target/release/little-ocr` バイナリを生成します。

### 2. テストスイートの確認

```bash
cd native && cargo test --release --workspace
```

Cargo がワークスペースの全単体・統合テストを実行し、全件パスを報告します。

## ワークスペースと API

### ネイティブ Rust クレート（`native/Cargo.toml`）

| クレート | 概要 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`fp32` / `t2` / `q8`）、`.q8pack`、`TaxonomyRegistry` のバイナリ読み書きライブラリ |
| `ocr-ffi` | `little_gemm.dll` / `liblittle_gemm.so` への実行時検証付き動的 FFI |
| `ocr-infer` | AVX2 行バッチ推論（`~264–277 ch/s`、`~3.61 MB` RAM）と日本語連続性事前分布を備えた `StandaloneRecogniser` CPU 推論ランタイム |
| `ocr-render` | 学習およびベンチマーク生成向けの `ab_glyph` + `rayon` オンザフライ グリフ・シーンレンダラー |
| `ocr-train` | Vulkan 1.3（`little-vk`）・Q8/T2 STE QAT・Model EMA・非対称 KL 蒸留を備えたネイティブ `Nano-Wide` 学習器 |
| `ocr-cli` | `train`、`bench`、`gen-mixed-bench`、`export` サブコマンドを備えた単一ネイティブバイナリ `little-ocr` |

### `ocr_infer::StandaloneRecogniser`

| メソッド | 概要 |
| :--- | :--- |
| `StandaloneRecogniser::load(locr_path, q8pack_paths)` | `.locr` バックボーン 1 件と 1 つ以上の `.q8pack` プロトタイプテーブルを読み込み |
| `encode(&mut self, cell_u8: &[u8; 1024])` | `32×32` の `u8` グレースケール画像を 128 次元 L2 正規化 `f32` 埋め込みへエンコード |
| `encode_batch(&mut self, cells: &[[u8; 1024]])` | 複数の `32×32` 画像を行単位でバッチエンコードし、128 次元 L2 正規化埋め込みを返却 |
| `predict_topk(&mut self, cell_u8: &[u8; 1024], k: usize)` | 読み込み済みの全 `.q8pack` プロトタイプをスコアリングし、top-k の `Prediction` を返却 |
| `predict_topk_batch(&mut self, cells: &[[u8; 1024]], k: usize)` | 読み込み済みの全 `.q8pack` プロトタイプを行単位でバッチ top-k スコアリング |
| `memory_footprint_bytes(&self)` | バックボーン・プロトタイプ・スクラッチバッファの `MemoryFootprint` 内訳を返却 |
| `using_native_gemm(&self)` | 実行時検証済みの `little_gemm` ライブラリが有効かどうかを返却 |

### 使用例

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

| 設定 | 場所 | デフォルト |
| :--- | :--- | :--- |
| `--preset` | `little-ocr train`（`nano`、`nano_wide`） | `nano_wide` |
| `--fonts` | `little-ocr train` | `data/fonts` |
| `--bgs` | `little-ocr train` | `None` |
| `--steps` | `little-ocr train` | `500` |
| `--batch-size` | `little-ocr train` | `64` |
| `--micro-batch` | `little-ocr train` | `2` |
| `--lr` | `little-ocr train` | `3e-4` |
| `--margin-end` | `little-ocr train` | `0.0`（ウォームスタート）/ `0.15`（スクラッチ） |
| `--quant` | `little-ocr train`（`fp32`、`q8`、`t2`） | `q8` |
| `--log-every` | `little-ocr train` | `10` |
| `RAYON_NUM_THREADS` | 環境変数 | `4` |

## 開発 (｀ω´)ゞ

リリースバイナリをビルドします：

```bash
cd native && cargo build --release -p ocr-cli
```

ワークスペースの全テストスイートを実行します：

```bash
cd native && cargo test --release --workspace
```

ネイティブ Rust で 10,084 クラスの `nano_wide` モデルを微調整します：

```bash
native/target/release/little-ocr train \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts \
  --out out/nano_wide_finetune
```

選択可能なモジュラー `.q8pack` スライスをエクスポートします：

```bash
native/target/release/little-ocr export \
  --in-q8pack models/pan_cjk_10k.q8pack \
  --out-dir out/packs
```

## ライセンス

MIT © stellarie. Made with ♡ (≧∀≦)
