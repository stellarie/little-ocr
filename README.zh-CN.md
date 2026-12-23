<div align="center">

# ♡ little-ocr ♡

**100% 原生零 Python 的 Rust 泛中日韩字符识别与训练引擎，纯 CPU 运行~**

[English](README.md) | 简体中文 | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

`little-ocr` (≧∀≦)

</div>

## 这是什么？

`little-ocr` 是一款 100% 原生 Rust 实现的紧凑型单字 OCR 引擎与训练器，面向泛中日韩汉字、假名、标点与 ASCII，零 Python 且零 PyTorch 依赖。

> 所有 Python 代码（`little_ocr/`、`tests/`、`pyproject.toml`）均已移除；此前的 Python 基线已冻结在 Git 标签 `v2-python-baseline-frozen`。

- **主干网络（`.locr`）**：4 层 Nano-Wide ViT 视觉编码器（`32×32` 灰度输入 -> `8×8` 分块网格 -> RMSNorm + SwiGLU + 二维分解 `rel_pos_h`/`rel_pos_w`，末层仅保留 CLS -> 128 维 L2 CosFace 向量），支持 `fp32`、三值化（`t2`）与 `q8` 量化。
- **模块化原型包（`.q8pack`）**：解耦的 `q8` 余弦原型表（`136 B/prototype`），覆盖 `10,084` 类 CJK/假名/标点/ASCII 字符，可按需切分为独立原型包（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`），或免重新训练追加零样本字符。
- **原生 Rust 工作区（`native/Cargo.toml`）**：`ocr-formats`、`ocr-ffi`、`ocr-infer`、`ocr-render`、`ocr-train` 与 `ocr-cli` 编译为单个原生二进制 `little-ocr`，并搭配原生 Rust `ocr-det` `.ldet` 文本检测器。
- **设备常驻 Vulkan 1.3 训练（`little-vk`）**：纯 Rust 字形/场景渲染搭配 GPU 训练（RX 6600 达 `~2,180–2,430 smp/s`），支持 Q8/T2 STE QAT、Model EMA 与非对称 KL 蒸馏。

直接运行 `little-ocr` 二进制文件或在 Rust 中链接 `ocr-infer`，即可在 CPU 上以毫秒级延迟完成检测、识别、评测、导出与训练。

## 架构概览

```text
+-----------------------------------------------------------------------------+
|  1. 文本检测 (ocr-det, .ldet)                                               |
|     输入图像                                                                |
|       -> 动态宽高比分块 (detect_tiled)                                      |
|       -> Q8 MobileNet-FPN (text_prob + line_kernel)                         |
|       -> 包含去重 + unclip_box + 多边形掩码裁剪                             |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  2. 字符识别 (ocr-infer, .locr + .q8pack)                                   |
|     32x32 分块 (8x8 网格)                                                   |
|       -> 4 层 Nano-Wide ViT (hidden=192, heads=6, ffn=384)                  |
|          RMSNorm + SwiGLU + 二维分解 rel_pos_h / rel_pos_w (末层仅 CLS)     |
|       -> L2 归一化 CosFace 检索 10,084 类 .q8pack (little-gemm AVX2)        |
+-----------------------------------------------------------------------------+
                                      ^
                                      : 导出 .locr + .q8pack
+-----------------------------------------------------------------------------+
|  3. 原生训练 (ocr-render + ocr-train)                                       |
|     纯 Rust 字形与场景渲染器 (ocr-render)                                   |
|       -> 设备常驻 Vulkan 1.3 训练 (little-vk)                               |
|       -> Q8/T2 STE QAT + Model EMA + 非对称 KL 蒸馏                         |
+-----------------------------------------------------------------------------+
```

### 模型宽度

| 架构 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` 体积（`t2` / `q8`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

## 模型体积与速度 (´ ˘ `)

发行版 [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2)（`nano_wide` `.locr` + 10,084 类 `.q8pack` + 原生 `.ldet` 检测器）的实测指标：

| 指标 | 实测值 |
| :--- | :--- |
| 发行版本 | [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) |
| 磁盘占用（`.locr` + `.q8pack`） | **`3.76 MiB`** |
| 推理内存（`ocr-infer`） | **`~3.61 MB`** |
| 词表覆盖 | **`10,084`** 类 CJK、假名、标点与 ASCII |
| 识别吞吐（CPU AVX2，`little-gemm`） | **`~264–277 ch/s`** |
| 检测延迟（`ocr-det`，`.ldet` @ `640×360` CPU） | **`48.8 ms`** |
| Vulkan 1.3 训练吞吐（`little-vk`，RX 6600） | **`~2,180–2,430 smp/s`** |

## 可复现评测

任何人都可以使用 `little-ocr` CLI 生成并运行内置的 1,500 条 5 领域评测集（`kanken`、`vn`、`hard`、`wiki`、`aozora`）：

```bash
# 1. 生成 1,500 条 5 领域评测池（每领域 300 条）
native/target/release/little-ocr gen-mixed-bench \
  --out bench_pool \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts

# 2. 在 CPU 上评测轮换抽取的 300 条样本
native/target/release/little-ocr bench \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --dir bench_pool \
  --sample 300
```

在全部五个评测领域中，发行版 [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) 的 Top-1 字符准确率达到 **98–99%+**：

| 领域 | 评测范围 | 典型 Top-1 准确率 |
| :--- | :--- | :--- |
| `kanken` | 汉字检定分级词组（10 级至 1 级） | `99%+` |
| `wiki` | 分级日语与中文百科文章 | `99%+` |
| `aozora` | 青空文库文学散文与旧字体文本 | `98–99%` |
| `vn` | 视觉小说对话框、描边与多样背景 | `98–99%+` |
| `hard` | 竖排、倾斜、低对比度与压力排版文本 | `96–98%+` |

## 环境要求

- Rust 工具链（Edition 2021，`cargo`）
- 可选：`little_gemm.dll` / `liblittle_gemm.so`，用于运行时校验的原生 C GEMM 加速（缺失时自动回退至纯 Rust）
- 可选：支持 Vulkan 1.3 的 GPU，用于 `little-vk` 训练加速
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

Cargo 会运行工作区的全部单元测试与集成测试，并报告全部通过。

## 工作区与 API

### 原生 Rust crate（`native/Cargo.toml`）

| Crate | 功能说明 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`fp32` / `t2` / `q8`）、`.q8pack` 与 `TaxonomyRegistry` 的二进制读写解析库。 |
| `ocr-ffi` | 面向 `little_gemm.dll` / `liblittle_gemm.so` 的运行时校验动态 FFI。 |
| `ocr-infer` | `StandaloneRecogniser` CPU 推理运行时，支持 AVX2 行级批推理（`~264–277 ch/s`，`~3.61 MB` 内存）与日语连续性先验。 |
| `ocr-render` | 基于 `ab_glyph` + `rayon` 的实时字形与场景渲染器，用于训练与评测集生成。 |
| `ocr-train` | 原生 `Nano-Wide` 训练器，支持 Vulkan 1.3（`little-vk`）、Q8/T2 STE QAT、Model EMA 与非对称 KL 蒸馏。 |
| `ocr-cli` | 单个原生 CLI 二进制 `little-ocr`，提供 `train`、`bench`、`gen-mixed-bench` 与 `export` 子命令。 |

### `ocr_infer::StandaloneRecogniser`

| 方法 | 功能说明 |
| :--- | :--- |
| `StandaloneRecogniser::load(locr_path, q8pack_paths)` | 加载一个 `.locr` 主干与一个或多个 `.q8pack` 原型表。 |
| `encode(&mut self, cell_u8: &[u8; 1024])` | 将 `32×32` `u8` 灰度切片编码为 128 维 L2 归一化 `f32` 向量。 |
| `encode_batch(&mut self, cells: &[[u8; 1024]])` | 对多个 `32×32` 灰度切片执行行级批量编码，输出 128 维 L2 归一化向量。 |
| `predict_topk(&mut self, cell_u8: &[u8; 1024], k: usize)` | 对所有已加载的 `.q8pack` 原型打分并返回 top-k `Prediction` 结果。 |
| `predict_topk_batch(&mut self, cells: &[[u8; 1024]], k: usize)` | 对所有已加载的 `.q8pack` 原型执行行级批量 top-k 打分。 |
| `memory_footprint_bytes(&self)` | 返回主干、原型与临时缓冲区的 `MemoryFootprint` 字节明细。 |
| `using_native_gemm(&self)` | 返回运行时校验的 `little_gemm` 加速库是否已启用。 |

### 调用示例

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

运行完整工作区测试套件：

```bash
cd native && cargo test --release --workspace
```

使用原生 Rust 微调 10,084 类 `nano_wide` 模型：

```bash
native/target/release/little-ocr train \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts \
  --out out/nano_wide_finetune
```

导出可选模块化 `.q8pack` 切片：

```bash
native/target/release/little-ocr export \
  --in-q8pack models/pan_cjk_10k.q8pack \
  --out-dir out/packs
```

## 许可证

MIT © stellarie. 用 ♡ 制作 (≧∀≦)
