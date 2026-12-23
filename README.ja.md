<div align="center">

# ♡ little-ocr ♡

**100% ネイティブ・Python ゼロの Rust 製パン CJK 文字認識・学習エンジン（CPU 動作）~**

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · 日本語

`stellarie/little-ocr` (≧∀≦)

</div>

## これは何？

`little-ocr` は、Python・PyTorch 依存ゼロで CPU 上にて動作する、100% ネイティブ Rust 製のパン CJK テキスト検出・1 文字認識・学習エンジンです。

> Python コード（`little_ocr/`、`tests/`、`pyproject.toml`）はすべて削除されました。以前の Python ベースラインは Git タグ `v2-python-baseline-frozen` に凍結されています。

- **エンドツーエンド CPU スタック（合計 `3.91 MiB`）。** `56.3K` パラメータの `.ldet` 検出器（`~100 KiB`）、`1.52M` パラメータの `.locr` Nano-Wide ViT エンコーダー、`1.29M` パラメータの `.q8pack` テーブル（`10,084` クラス）、任意の `64.6 KiB` 行コンテキストアダプターで構成されます。
- **ネイティブ Rust ワークスペースと Vulkan 1.3 学習器。** 7 クレート（`ocr-formats`、`ocr-ffi`、`ocr-infer`、`ocr-det`、`ocr-render`、`ocr-train`、`ocr-cli`）から単一バイナリ `little-ocr` をビルドでき、純 Rust の `little-vk` GPU 学習を内蔵します。

単一バイナリ `little-ocr` を実行するか Rust から `ocr-infer` をリンクするだけで、CPU 上にてミリ秒単位でパン CJK の検出・認識・評価・エクスポート・学習を行えます ♡

<p align="center"><img src="docs/neko_walkthrough.gif" alt="スクリーン切り出し画像から ocr-det 検出、8x8 パッチ化、2D 相対位置アテンションを備えた 4 層 Nano-Wide ViT、.q8pack CosFace プロトタイプ検索を経て漢字「猫」を認識する 5 段階アニメーション図。" width="860"></p>

## なぜ 2.88M パラメータで 10,084 文字の CJK を CPU 認識できるのか (´ ˘ `)

多くの CJK OCR は Python や ONNX Runtime 上で数十〜数百 MB の重みを動かします。`little-ocr` はアーキテクチャ・量子化・ランタイムを一体設計し、検出から認識までの全スタックを **`2.88M` パラメータ（`3.91 MiB`）** に収めています：

1. **フレームワーク税ゼロ。** 純 Rust と実行時検証付き `little-gemm` AVX2 カーネルにより、インタプリタやグラフ実行基盤のオーバーヘッドを省き CPU サイクルを行列演算に集中させます（`~264–277 ch/s`、`~3.61 MB` RAM）。
2. **因子化 CosFace + `.q8pack`。** 重い自己回帰デコーダーの代わりに、`1.52M` パラメータの ViT が `32×32` 画像を `128-D` 単位ベクトルへ写像し、1 回の AVX2 GEMM で全 `10,084` 件の Q8 プロトタイプ（`136 B/クラス`）を採点します。分離テーブルにより地域別パック（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）への分割や再学習なしのゼロショット追加が可能です。
3. **L2 キャッシュ常駐の検出器（`56.3K` パラメータ）。** `~100 KiB` の Q8 MobileNet-FPN `.ldet` は CPU の L2 キャッシュ内に収まり（`640×360` で `48.8 ms`）、動的アスペクト比タイリング（`detect_tiled`）とポリゴンマスク切り出しで小さな文字も鮮明に抽出します。
4. **2D 分解 `rel_pos` + `64.6 KiB` 行コンテキストアダプター。** 分解型 `rel_pos_h`/`rel_pos_w`（`+3.56 KiB`）が切り出し位置の微小なズレに対するシフト不変性を保ち、任意の `64.6 KiB` 双方向行コンテキストアダプターが類似文字（`I/l/1`、`ー/一`、`っ/つ`）を判別します。
5. **デバイス常駐 Vulkan 1.3 QAT（`little-vk`）。** 純 Rust グリフ合成から GPU 学習（RX 6600 で `~2,180–2,430 smp/s`）までを一気通貫で実行し、Q8/T2 STE QAT・Model EMA・非対称 KL 蒸留によって、量子化重みを Python なしで*量子化制約の内側*から学習します。

## アーキテクチャ

<p align="center"><img src="docs/architecture.ja.png" alt="little-ocr のアーキテクチャ図。上段に入力画像から ocr-det のテキスト検出と ocr-infer の文字認識へ至る CPU 推論パイプライン、中段に .ldet・.locr・.q8pack のローカルバイナリ成果物、下段に ocr-render のグリフ合成から ocr-train と little-vk へ至るネイティブ Vulkan 1.3 学習パイプラインを示します。" width="860"></p>

### モデル構成

| 構成 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` サイズ（`t2` / `q8`） |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

### リリース [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) サイズとスループット

| 指標 | 値 |
| :--- | :--- |
| ディスク容量（`.locr` + `.q8pack`） | **`3.76 MiB`**（`.ldet` + 行コンテキストアダプター込みで `3.91 MiB`） |
| 推論 RAM（`ocr-infer`） | **`~3.61 MB`** |
| 語彙カバレッジ | **`10,084`** クラス（CJK・仮名・句読点・ASCII） |
| 認識スループット（CPU AVX2、`little-gemm`） | **`~264–277 ch/s`** |
| 検出レイテンシ（`ocr-det`、`.ldet` @ `640×360` CPU） | **`48.8 ms`** |
| Vulkan 1.3 学習スループット（`little-vk`、RX 6600） | **`~2,180–2,430 smp/s`** |

## 再現可能な評価

お手元のフォントで内蔵の 1,500 件・5 ドメイン合成プールを生成して CPU 上で直接評価できます。任意のラベル付きデータセットディレクトリを `--dir` に指定することもできます：

```bash
# 1. 1,500 件の 5 ドメイン評価プールを生成（各ドメイン 300 件）
native/target/release/little-ocr gen-mixed-bench \
  --out bench_pool \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts

# 2. CPU 上でローテーション抽出 300 件を評価（独自のデータセットを --dir に指定可能）
native/target/release/little-ocr bench \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --dir bench_pool \
  --sample 300
```

| ドメイン | 対象範囲 |
| :--- | :--- |
| `kanken` | 漢検レベル別の漢字熟語（10 級〜1 級） |
| `wiki` | 難易度別の日本語・中国語百科事典テキスト |
| `aozora` | 青空文庫の文学散文・旧字旧仮名遣い |
| `vn` | ビジュアルノベルの会話枠・縁取り・多様な背景 |
| `hard` | 縦書き・傾き・低コントラスト・高負荷レイアウト |

### 検出・認識サンプル

<p align="center"><img src="docs/samples_showcase.png" alt="5 つの評価ドメイン（kanken・wiki・aozora・vn・hard）における little-ocr の検出・認識サンプル。ocr-det のバウンディングボックスと ocr-infer の 100% 完全一致出力を示します。" width="860"></p>

公開 Steam ストアのビジュアルノベル実スクリーンショットに対する CPU での実検出・認識例（`ocr-det` + `ocr-infer`）：

<p align="center"><img src="docs/vn_real_showcase.png" alt="日本語・簡体字中国語・繁体字中国語の公開 Steam ビジュアルノベル実スクリーンショットにおける ocr-det のバウンディングボックスと ocr-infer の 100% 完全一致出力サンプル。" width="860"></p>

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

### 2. ワークスペーステストの実行

```bash
cd native && cargo test --release --workspace
```

Cargo がワークスペースの単体・統合テストスイートを実行します。

### 3. 画像からテキストを読み取る

```bash
native/target/release/little-ocr read image.png \
  --det det_q8.ldet \
  --locr model.locr \
  --q8pack pack.q8pack
```

`model.locr` と同じディレクトリに `context_adapter.bin`（または `context_adapter_v2.bin`）がある場合、`little-ocr read` はデフォルトで自動読み込みします（無効化は `--no-context-adapter`、JSON 出力は `--json`、`#e0679a` の検出枠描画は `--overlay out.png`）。

## ワークスペースと API

### ネイティブ Rust クレート（`native/Cargo.toml`）

| クレート | 概要 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`fp32` / `t2` / `q8`）、`.q8pack`、`TaxonomyRegistry` のバイナリ読み書きライブラリ |
| `ocr-ffi` | `little_gemm.dll` / `liblittle_gemm.so` への実行時検証付き動的 FFI |
| `ocr-det` | 動的アスペクト比タイリング（`detect_tiled`）とポリゴンマスク切り出しを備えたネイティブ `.ldet` Q8 MobileNet-FPN テキスト検出器 |
| `ocr-infer` | AVX2 行バッチ推論（`~264–277 ch/s`、`~3.61 MB` RAM）と日本語連続性事前分布を備えた `StandaloneRecogniser` CPU 推論ランタイム |
| `ocr-render` | 学習およびベンチマーク生成向けの `ab_glyph` + `rayon` オンザフライ グリフ・シーンレンダラー |
| `ocr-train` | Vulkan 1.3（`little-vk`）・Q8/T2 STE QAT・Model EMA・非対称 KL 蒸留を備えたネイティブ `Nano-Wide` 学習器 |
| `ocr-cli` | `read`、`train`、`bench`、`gen-mixed-bench`、`export` サブコマンドを備えた単一ネイティブバイナリ `little-ocr` |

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

ワークスペースのテストスイートを実行します：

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
