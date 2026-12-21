<div align="center">

# ♡ little-ocr ♡

**100% ネイティブ・Python ゼロの Rust 製パン CJK 文字認識・学習エンジン（CPU 動作）~**

[English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | 日本語

`little-ocr` (≧∀≦)

</div>

## これは何？

`little-ocr` は、パン CJK 漢字・仮名・英数字・古籍文字向けの 100% ネイティブ Rust 製 1 文字 OCR エンジンおよび学習器です。Python や PyTorch への依存は一切ありません。

> Python コード（`little_ocr/`、`tests/`、`pyproject.toml`）はすべて削除されました。以前の Python ベースラインは Git タグ `v2-python-baseline-frozen` に凍結されています。

- **バックボーン（`.locr`）**: ビジョンエンコーダー（`32x32` グレースケール -> `6x6` ストライド 4・パディング 1 の重複パッチ -> 4 層 RMSNorm/Attention/SwiGLU（最終ブロックは CLS のみ）-> 128 次元 L2 CosFace 埋め込み）です。`fp32`・3 値化（`t2`）・`q8` 量子化に対応し、`nano`、`nano_wide`、`base` の 3 構成を用意しています。
- **モジュラープロトタイプパック（`.q8pack`）**: 分離型の `q8` コサインプロトタイプテーブル（`136 B/prototype`）です。選択可能なパック（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）へ分割でき、単体読み込み・複数併用・再学習なしのゼロショット追加に対応します。
- **ネイティブ Rust ワークスペース（`native/Cargo.toml`、6 クレート）**: `ocr-formats`、`ocr-ffi`、`ocr-infer`、`ocr-render`、`ocr-train`、`ocr-cli` から構成され、単一のネイティブバイナリ `little-ocr` としてビルドされます。

単一バイナリ `little-ocr` を実行するか、Rust から `ocr-infer` をリンクするだけで、CPU 上にてミリ秒単位で学習・評価・エクスポート・文字認識を行えます。

### アーキテクチャ

| 構成 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` サイズ（`t2` / `q8`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## 実測データ (´ ˘ `)

以下の数値はすべて、`little-ocr bench`（`little_gemm.dll` / `liblittle_gemm.so` を使用した `StandaloneRecogniser`）による 416 枚・`7,192` 文字マルチカテゴリ評価の CPU 実測結果です。

### 416 枚ベンチマーク（`7,192` 文字、`little-ocr bench`）

| 実行 | クラス数と範囲 | Top-1 / Top-5 | スループット（レイテンシ） | メモリ使用量 | ディスク容量 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`v2_nano_wide_10k_q8`** | 凍結チャンピオン（10,084 パン CJK + VN 句読点/英数字） | **`97.00%`** / **`99.81%`** | **`260.9 ch/s`**（`3.83 ms/char`） | **`3.62 MB`** 推論 RAM | **`3.93 MB`** |
| **`v2_native_rust_10k_q8_clean`** | ネイティブ Rust 300 ステップ微調整（10,084 クラス、`kanken` `98.80%`、`articles` `95.71%`） | **`92.81%`** / **`99.21%`** | **`284.2 ch/s`**（`3.52 ms/char`） | **`74.53 MB`** 学習ピーク RAM（PyTorch 比 46 分の 1） | **`3.76 MB`** |

### ネイティブパイプライン指標

| コンポーネント | 実測性能・フットプリント |
| :--- | :--- |
| `ocr-infer`（`StandaloneRecogniser`） | `little_gemm` 経由で `~3.5–3.8 ms/char`、常駐メモリ `2.57–3.61 MB` |
| `ocr-render`（`ab_glyph` + `rayon`） | オンザフライ VN ボックスレンダラー `16,000` グリフ/秒、32× `64×64` グレースケールタイル = `128 KB` RAM |
| `ocr-train`（`Nano-Wide` + `TrainArena`） | 融合 CosFace 搭載の専用 5 演算子学習器、10,084 クラスで学習ピーク RAM **`74.53 MB`** |

## 動作要件

- Rust ツールチェーン（Edition 2021、`cargo`）
- 任意: 実行時検証付きネイティブ C GEMM 高速化用の `little_gemm.dll` / `liblittle_gemm.so`（未導入時は純 Rust へ自動フォールバックします）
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

Cargo がワークスペースの全単体・統合テストを実行し、`13/13` パスを報告します。

## ワークスペースと API

### ネイティブ Rust クレート（`native/Cargo.toml`）

| クレート | 概要 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`fp32` / `t2` / `q8`）、`.q8pack`、`TaxonomyRegistry` のバイナリ読み書きライブラリ |
| `ocr-ffi` | `little_gemm.dll` / `liblittle_gemm.so` への実行時検証付き動的 FFI |
| `ocr-infer` | `StandaloneRecogniser` CPU 推論ランタイム（`~3.5–3.8 ms/char`、`2.57–3.61 MB` RAM） |
| `ocr-render` | `ab_glyph` + `rayon` オンザフライ VN ボックスレンダラー（`16k` グリフ/秒、`128 KB` タイル RAM） |
| `ocr-train` | 融合 CosFace と `TrainArena` を備えた専用 5 演算子 `Nano-Wide` 学習器（ピーク RAM `74.53 MB`） |
| `ocr-cli` | `train`、`bench`、`export` サブコマンドを備えた単一ネイティブバイナリ `little-ocr` |

### `ocr_infer::StandaloneRecogniser`

| メソッド | 概要 |
| :--- | :--- |
| `StandaloneRecogniser::load(locr_path, q8pack_paths)` | `.locr` バックボーン 1 件と 1 つ以上の `.q8pack` プロトタイプテーブルを読み込み |
| `encode(&mut self, cell_u8: &[u8; 1024])` | `32x32` の `u8` グレースケール画像を 128 次元 L2 正規化 `f32` 埋め込みへエンコード |
| `predict_topk(&mut self, cell_u8: &[u8; 1024], k: usize)` | 読み込み済みの全 `.q8pack` プロトタイプをスコアリングし、top-k の `Prediction` を返却 |
| `memory_footprint_bytes(&self)` | バックボーン・プロトタイプ・スクラッチバッファの `MemoryFootprint` 内訳を返却 |
| `using_native_gemm(&self)` | 実行時検証済みの `little_gemm` ライブラリが有効かどうかを返却 |

### 使用例

```rust
use ocr_infer::StandaloneRecogniser;

let mut rec = StandaloneRecogniser::load(
    "runs/v2_nano_wide_10k_q8/little_ocr_v2_nano_wide.locr",
    &["runs/v2_nano_wide_10k_q8/pan_cjk.q8pack"],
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

ワークスペースの全テストスイートを実行します（`13/13` パス）：

```bash
cd native && cargo test --release --workspace
```

ネイティブ Rust で 10,084 クラスの `nano_wide` モデルを微調整します：

```bash
native/target/release/little-ocr train --init-locr runs/v2_nano_wide_10k_q8/little_ocr_v2_nano_wide.locr --init-pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --fonts data/fonts --bgs runs/steam_vn_corpus/backgrounds --out runs/v2_native_rust_10k_q8_clean
```

416 枚ベンチマークを実行します：

```bash
native/target/release/little-ocr bench --locr runs/v2_nano_wide_10k_q8/little_ocr_v2_nano_wide.locr --pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --manifest runs/vn_benchmark/manifest.json
```

選択可能なモジュラー `.q8pack` スライスをエクスポートします：

```bash
native/target/release/little-ocr export --in-q8pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --out-dir runs/v2_nano_wide_10k_q8/packs
```

## ライセンス

MIT © stellarie. Made with ♡ (≧∀≦)
