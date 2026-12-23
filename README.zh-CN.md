<div align="center">

# ♡ little-ocr ♡

**100% 原生零 Python 的 Rust 泛中日韩字符识别与训练引擎，纯 CPU 运行~**

[English](README.md) | 简体中文 | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## 这是什么？

`little-ocr` 是一款 100% 原生 Rust 实现的紧凑型单字 OCR 引擎与训练器，面向泛中日韩汉字、假名、字母数字与古籍字体，零 Python 且零 PyTorch 依赖。

> 所有 Python 代码（`little_ocr/`、`tests/`、`pyproject.toml`）均已移除；此前的 Python 基线已冻结在 Git 标签 `v2-python-baseline-frozen`。

- **主干网络（`.locr`）**：视觉编码器（`32x32` 灰度输入 -> `6x6` 步幅 4 填充 1 重叠分块 -> 4 层 RMSNorm/Attention/SwiGLU 且末层仅保留 CLS -> 128 维 L2 CosFace 向量），支持 `fp32`、三值化（`t2`）与 `q8` 量化，提供 `nano`、`nano_wide` 与 `base` 三种宽度配置。
- **模块化原型包（`.q8pack`）**：解耦的 `q8` 余弦原型表（`136 B/prototype`），可按需切分为独立原型包（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`），支持单独加载、组合加载或免重新训练追加零样本字符。
- **原生 Rust 工作区（`native/Cargo.toml`，6 个 crate）**：`ocr-formats`、`ocr-ffi`、`ocr-infer`、`ocr-render`、`ocr-train` 与 `ocr-cli`，编译为单个原生二进制 `little-ocr`，并搭配原生 Rust `ocr-det` `.ldet` 检测器（`640×360` 仅 `48.82 ms`，工作区测试 `27/27` 通过）。
- **设备常驻 Vulkan 训练（`little-vk`）**：RX 6600 上 GPU 训练吞吐达 `~2,330–2,434 smp/s`（较 CPU AVX2 快约 12–17×），配备 2× 扩充 VN 背景（`1,726` 张）与 `72` 个活跃字体。
- **行级批量推理与日语先验**：支持 `encode_batch` / `predict_topk_batch`（经 `little_gemm` CPU AVX2 达 `~272 ch/s`）、字距锚定 `em_side` 与行级日语排版/文字连续性先验。

直接运行 `little-ocr` 二进制文件或在 Rust 中链接 `ocr-infer`，即可在 CPU 上以毫秒级延迟完成训练、评测、导出与字符识别。

### 模型架构

| 架构 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` 体积（`t2` / `q8`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## 实测数据 (´ ˘ `)

以下数据全部来自发行版 [`v1.1`](https://github.com/stellarie/little-ocr/releases/tag/v1.1)（`v4_vk_r3` + `det_nano_q8_v3`）上 `little-ocr bench`（`StandaloneRecogniser` 配合 `little_gemm.dll` / `liblittle_gemm.so`）与此前 `chibipop` 端到端实机运行的实测结果。

### 冠军模型：`v4_vk_r3`（[`v1.1`](https://github.com/stellarie/little-ocr/releases/tag/v1.1)，磁盘占用 `3.76 MiB`）

`little_ocr_v2_nano_wide.locr`（`1,755,051 B`）+ `pan_cjk_10k.q8pack`（`2,185,259 B`，10,000 类 CJK + 假名 + 标点 + ASCII），推理内存 **`~3.61 MB`**，CPU AVX2 吞吐 **`~272 ch/s`**。

| 评测集 | Top-1 / Top-5 | 分类明细 |
| :--- | :--- | :--- |
| **416 张 `vn_benchmark`**（oracle 框，`7,192` 字） | **`99.35%`** / **`99.97%`** | **`vn_scenes` `99.68%`**、`articles_graded` `99.49%`、`kanken` `99.28%`、`orientations` `98.45%` |
| **832 张 `vn_benchmark_v2`**（oracle 框，`14,753` 字） | **`98.85%`** / **`99.91%`** | **`vn_scenes` `98.59%`**、`lowres_crop` `96.88%`、`articles_graded` `99.54%`、`kanken` `99.28%`、`orientations` `97.66%` |
| **轮换 300/1,500 `mixed_benchmark_pool`**（`kanken` / `vn` / `hard` / `wiki` / `aozora`，28 字体） | **`98.19%`** 均值（3 次抽样） / **`99.76%`** | `kanken` `99.73%`、`wiki` `99.03%`、`aozora` `98.71%`、`vn` `98.67%`、`hard` `96.15%` |

### `chibipop` 端到端实机表现（`v3_vn_climb_r4` + `det_v3`，无 oracle 框）

> 以上为上一代冠军 `v3_vn_climb_r4` + `det_v3` 的实测数据（`v4_vk_r3` 的 `chibipop` 端到端实机评测待补测）。

| 测试集 | 结果 | 亮点 |
| :--- | :--- | :--- |
| **416 张 `vn_benchmark`** | **`93.85%`** CharAcc / **`55.29%`** LineExact | **`45.9 ms` p50**（`2.48 ms/ch`），所有 `vn_scenes` 子类均 `>92%`，`articles_graded/hard_ja` 达 **`99.55%`** |
| **`bench_all.py` 实机压力测试** | **`6.69%`** 总体 CER | `vn_hires_4lines.png`（`90/90`）、`test_500x100.png`（`61/61`）、`stress_kana_punct.png`（`23/23`）、`stress_vn_white.png`（`18/18`）均达 **`0.0%` CER（100% 精确）** |

### 原生管线指标

| 组件 | 实测性能与资源占用 |
| :--- | :--- |
| `ocr-infer`（`StandaloneRecogniser`） | 经 `little_gemm` AVX2 行级批推理达 `~272 ch/s`，推理内存 `~3.61 MB` |
| `ocr-det`（`.ldet` 原生检测器） | `640×360` CPU 实测 **`48.82 ms`** |
| `ocr-render`（`ab_glyph` + `rayon`） | 实时 VN 对话框渲染器达 `16,000` 字形/秒，32× `64×64` 灰度瓦片仅占 `128 KB` 内存 |
| `ocr-train`（`Nano-Wide` + `little-vk` / `TrainArena`） | 经 `little-vk` 设备常驻 Vulkan 训练（RX 6600 达 **`~2,330–2,434 smp/s`**，较 CPU AVX2 快约 12–17×；`1,726` 张 VN 背景、`72` 个活跃字体）；CPU `TrainArena` 10,084 类峰值内存 **`74.53 MB`** |

## 环境要求

- Rust 工具链（Edition 2021，`cargo`）
- 可选：`little_gemm.dll` / `liblittle_gemm.so`，用于运行时校验的原生 C GEMM 加速（缺失时自动回退至纯 Rust）
- 零 Python、零 PyTorch 依赖

## 安装

### 1. 编译原生二进制

```bash
cd native && cargo build --release -p ocr-cli
```

Cargo 会编译整个工作区并输出独立的 `native/target/release/little-ocr` 二进制文件。

### 2. 运行测试套件

```bash
cd native && cargo test --release --workspace
```

Cargo 会运行工作区的全部单元测试与集成测试，并报告 `27/27` 通过。

## 工作区与 API

### 原生 Rust crate（`native/Cargo.toml`）

| Crate | 功能说明 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`fp32` / `t2` / `q8`）、`.q8pack` 与 `TaxonomyRegistry` 的二进制读写解析库。 |
| `ocr-ffi` | 面向 `little_gemm.dll` / `liblittle_gemm.so` 的运行时校验动态 FFI。 |
| `ocr-infer` | `StandaloneRecogniser` CPU 推理运行时，支持 AVX2 行级批推理（`~277 ch/s`，`~3.61 MB` 内存）与日语连续性先验。 |
| `ocr-render` | 基于 `ab_glyph` + `rayon` 的实时 VN 对话框渲染器（`16k` 字形/秒，`128 KB` 瓦片内存）。 |
| `ocr-train` | 定制 5 算子 `Nano-Wide` 训练器，内置融合 CosFace 与 `TrainArena`（峰值内存 `74.53 MB`）。 |
| `ocr-cli` | 单个原生 CLI 二进制 `little-ocr`，提供 `train`、`bench` 与 `export` 子命令。 |

### `ocr_infer::StandaloneRecogniser`

| 方法 | 功能说明 |
| :--- | :--- |
| `StandaloneRecogniser::load(locr_path, q8pack_paths)` | 加载一个 `.locr` 主干与一个或多个 `.q8pack` 原型表。 |
| `encode(&mut self, cell_u8: &[u8; 1024])` | 将 `32x32` `u8` 灰度切片编码为 128 维 L2 归一化 `f32` 向量。 |
| `encode_batch(&mut self, cells: &[[u8; 1024]])` | 对多个 `32x32` 灰度切片执行行级批量编码，输出 128 维 L2 归一化向量。 |
| `predict_topk(&mut self, cell_u8: &[u8; 1024], k: usize)` | 对所有已加载的 `.q8pack` 原型打分并返回 top-k `Prediction` 结果。 |
| `predict_topk_batch(&mut self, cells: &[[u8; 1024]], k: usize)` | 对所有已加载的 `.q8pack` 原型执行行级批量 top-k 打分。 |
| `memory_footprint_bytes(&self)` | 返回主干、原型与临时缓冲区的 `MemoryFootprint` 字节明细。 |
| `using_native_gemm(&self)` | 返回运行时校验的 `little_gemm` 加速库是否已启用。 |

### 调用示例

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

## 配置

| 参数 | 位置 | 默认值 |
| :--- | :--- | :--- |
| `--preset` | `little-ocr train`（`nano`、`nano_wide`） | `nano_wide` |
| `--fonts` | `little-ocr train` | `data/fonts` |
| `--bgs` | `little-ocr train` | `None` |
| `--steps` | `little-ocr train` | `500` |
| `--batch-size` | `little-ocr train` | `64` |
| `--micro-batch` | `little-ocr train` | `2` |
| `--lr` | `little-ocr train` | `3e-4` |
| `--margin-end` | `little-ocr train` | `0.0`（热启动）/ `0.15`（从头训练） |
| `--quant` | `little-ocr train`（`fp32`、`q8`、`t2`） | `q8` |
| `--log-every` | `little-ocr train` | `10` |
| `RAYON_NUM_THREADS` | 环境变量 | `4` |

## 开发 (｀ω´)ゞ

编译发布版二进制：

```bash
cd native && cargo build --release -p ocr-cli
```

运行完整工作区测试套件（`27/27` 通过）：

```bash
cd native && cargo test --release --workspace
```

使用原生 Rust 微调 10,084 类 `nano_wide` 模型：

```bash
native/target/release/little-ocr train --init-locr runs/v2_nano_wide_10k_q8/little_ocr_v2_nano_wide.locr --init-pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --fonts data/fonts --bgs runs/steam_vn_corpus/backgrounds --out runs/v2_native_rust_10k_q8_clean
```

运行 416 张多类别评测：

```bash
native/target/release/little-ocr bench --locr runs/v3_vn_climb_r4/model.locr --pack runs/v3_vn_climb_r4/pack.q8pack --manifest runs/vn_benchmark/manifest.json
```

导出可选模块化 `.q8pack` 切片：

```bash
native/target/release/little-ocr export --in-q8pack runs/v2_nano_wide_10k_q8/pan_cjk.q8pack --out-dir runs/v2_nano_wide_10k_q8/packs
```

## 许可证

MIT © stellarie. 用 ♡ 制作 (≧∀≦)
