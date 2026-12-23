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
- **ネイティブ Rust ワークスペース（`native/Cargo.toml`、6 クレート）**: `ocr-formats`、`ocr-ffi`、`ocr-infer`、`ocr-render`、`ocr-train`、`ocr-cli` から構成され、単一のネイティブバイナリ `little-ocr` としてビルドされます。さらにネイティブ Rust 製 `ocr-det`（`.ldet`）検出器（`640×360` で `48.82 ms`、ワークスペーステスト `27/27` パス）を備えます。
- **デバイス常駐 Vulkan 学習（`little-vk`）**: RX 6600 上で `~2,330–2,434 smp/s` の GPU 学習（CPU AVX2 比 約 12–17× 高速）を実現し、2× 拡張した VN 背景（`1,726` 枚）と `72` 個のアクティブフォントに対応します。
- **行単位バッチ推論と日本語事前分布**: `encode_batch` / `predict_topk_batch`（`little_gemm` CPU AVX2 経由で `~272 ch/s`）、ピッチ基準の `em_side`、行レベルの日本語組版・文字種連続性事前分布に対応します。

単一バイナリ `little-ocr` を実行するか、Rust から `ocr-infer` をリンクするだけで、CPU 上にてミリ秒単位で学習・評価・エクスポート・文字認識を行えます。

### アーキテクチャ

| 構成 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` サイズ（`t2` / `q8`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## 実測データ (´ ˘ `)

以下の数値はすべて、リリース [`v1.1`](https://github.com/stellarie/little-ocr/releases/tag/v1.1)（`v4_vk_r3` + `det_nano_q8_v3`）における `little-ocr bench`（`little_gemm.dll` / `liblittle_gemm.so` 使用の `StandaloneRecogniser`）および従来の `chibipop` エンドツーエンド実機実行の実測結果です。

### チャンピオンモデル: `v4_vk_r3`（[`v1.1`](https://github.com/stellarie/little-ocr/releases/tag/v1.1)、ディスク容量 `3.76 MiB`）

`little_ocr_v2_nano_wide.locr`（`1,755,051 B`）+ `pan_cjk_10k.q8pack`（`2,185,259 B`、10,000 クラス: CJK + 仮名 + 句読点 + ASCII）、推論 RAM **`~3.61 MB`**、CPU AVX2 スループット **`~272 ch/s`**。

| ベンチマーク | Top-1 / Top-5 | カテゴリ内訳 |
| :--- | :--- | :--- |
| **416 枚 `vn_benchmark`**（オラクル枠、`7,192` 文字） | **`99.35%`** / **`99.97%`** | **`vn_scenes` `99.68%`**、`articles_graded` `99.49%`、`kanken` `99.28%`、`orientations` `98.45%` |
| **832 枚 `vn_benchmark_v2`**（オラクル枠、`14,753` 文字） | **`98.85%`** / **`99.91%`** | **`vn_scenes` `98.59%`**、`lowres_crop` `96.88%`、`articles_graded` `99.54%`、`kanken` `99.28%`、`orientations` `97.66%` |
| **ローテーション 300/1,500 `mixed_benchmark_pool`**（`kanken` / `vn` / `hard` / `wiki` / `aozora`、28 フォント） | **`98.19%`** 平均（3 回抽出） / **`99.76%`** | `kanken` `99.73%`、`wiki` `99.03%`、`aozora` `98.71%`、`vn` `98.67%`、`hard` `96.15%` |

### `chibipop` エンドツーエンド実機評価（`v3_vn_climb_r4` + `det_v3`、オラクル枠なし）

> 前世代チャンピオン `v3_vn_climb_r4` + `det_v3` での実測値です（`v4_vk_r3` の `chibipop` 実機評価は未実施）。

| スイート | 結果 | ハイライト |
| :--- | :--- | :--- |
| **416 枚 `vn_benchmark`** | **`93.85%`** CharAcc / **`55.29%`** LineExact | **`45.9 ms` p50**（`2.48 ms/ch`）、全 `vn_scenes` サブタイプ `>92%`、`articles_graded/hard_ja` **`99.55%`** |
| **`bench_all.py` 実機ストレススイート** | **`6.69%`** 全体 CER | `vn_hires_4lines.png`（`90/90`）、`test_500x100.png`（`61/61`）、`stress_kana_punct.png`（`23/23`）、`stress_vn_white.png`（`18/18`）で **`0.0%` CER（100% 一致）** |

### ネイティブパイプライン指標

| コンポーネント | 実測性能・フットプリント |
| :--- | :--- |
| `ocr-infer`（`StandaloneRecogniser`） | `little_gemm` AVX2 行バッチ推論で `~272 ch/s`、推論 RAM `~3.61 MB` |
| `ocr-det`（`.ldet` ネイティブ検出器） | `640×360` CPU 実測 **`48.82 ms`** |
| `ocr-render`（`ab_glyph` + `rayon`） | オンザフライ VN ボックスレンダラー `16,000` グリフ/秒、32× `64×64` グレースケールタイル = `128 KB` RAM |
| `ocr-train`（`Nano-Wide` + `little-vk` / `TrainArena`） | `little-vk` 経由のデバイス常駐 Vulkan 学習（RX 6600 で **`~2,330–2,434 smp/s`**、CPU AVX2 比 約 12–17× 高速、`1,726` VN 背景・`72` フォント）、CPU `TrainArena` は 10,084 クラスでピーク RAM **`74.53 MB`** |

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

Cargo がワークスペースの全単体・統合テストを実行し、`27/27` パスを報告します。

## ワークスペースと API

### ネイティブ Rust クレート（`native/Cargo.toml`）

| クレート | 概要 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`fp32` / `t2` / `q8`）、`.q8pack`、`TaxonomyRegistry` のバイナリ読み書きライブラリ |
| `ocr-ffi` | `little_gemm.dll` / `liblittle_gemm.so` への実行時検証付き動的 FFI |
| `ocr-infer` | AVX2 行バッチ推論（`~277 ch/s`、`~3.61 MB` RAM）と日本語連続性事前分布を備えた `StandaloneRecogniser` CPU 推論ランタイム |
| `ocr-render` | `ab_glyph` + `rayon` オンザフライ VN ボックスレンダラー（`16k` グリフ/秒、`128 KB` タイル RAM） |
| `ocr-train` | 融合 CosFace と `TrainArena` を備えた専用 5 演算子 `Nano-Wide` 学習器（ピーク RAM `74.53 MB`） |
| `ocr-cli` | `train`、`bench`、`export` サブコマンドを備えた単一ネイティブバイナリ `little-ocr` |

### `ocr_infer::StandaloneRecogniser`

| メソッド | 概要 |
| :--- | :--- |
| `StandaloneRecogniser::load(locr_path, q8pack_paths)` | `.locr` バックボーン 1 件と 1 つ以上の `.q8pack` プロトタイプテーブルを読み込み |
| `encode(&mut self, cell_u8: &[u8; 1024])` | `32x32` の `u8` グレースケール画像を 128 次元 L2 正規化 `f32` 埋め込みへエンコード |
| `encode_batch(&mut self, cells: &[[u8; 1024]])` | 複数の `32x32` 画像を行単位でバッチエンコードし、128 次元 L2 正規化埋め込みを返却 |
| `predict_topk(&mut self, cell_u8: &[u8; 1024], k: usize)` | 読み込み済みの全 `.q8pack` プロトタイプをスコアリングし、top-k の `Prediction` を返却 |
| `predict_topk_batch(&mut self, cells: &[[u8; 1024]], k: usize)` | 読み込み済みの全 `.q8pack` プロトタイプを行単位でバッチ top-k スコアリング |
| `memory_footprint_bytes(&self)` | バックボーン・プロトタイプ・スクラッチバッファの `MemoryFootprint` 内訳を返却 |
| `using_native_gemm(&self)` | 実行時検証済みの `little_gemm` ライブラリが有効かどうかを返却 |

### 使用例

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

ワークスペースの全テストスイートを実行します（`27/27` パス）：

```bash
cd native && cargo test --release --workspace
```

ネイティブ Rust で 10,084 クラスの `nano_wide` モデルを微調整します：

```bash
native/target/release/little-ocr train --init-locr runs/v2_nano_wide_10k_q8/little_ocr_v2_nano_wide.locr --init-pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --fonts data/fonts --bgs runs/steam_vn_corpus/backgrounds --out runs/v2_native_rust_10k_q8_clean
```

416 枚ベンチマークを実行します：

```bash
native/target/release/little-ocr bench --locr runs/v3_vn_climb_r4/model.locr --pack runs/v3_vn_climb_r4/pack.q8pack --manifest runs/vn_benchmark/manifest.json
```

選択可能なモジュラー `.q8pack` スライスをエクスポートします：

```bash
native/target/release/little-ocr export --in-q8pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --out-dir runs/v2_nano_wide_10k_q8/packs
```

## ライセンス

MIT © stellarie. Made with ♡ (≧∀≦)
