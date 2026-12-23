<div align="center">

# ♡ little-ocr ♡

**100% 原生零 Python 的 Rust 泛中日韩字符识别与训练引擎，纯 CPU 运行~**

[English](README.md) · 简体中文 · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-ocr` (≧∀≦)

</div>

## 这是什么？

`little-ocr` 是一款 100% 原生 Rust 实现的泛中日韩文本检测、单字识别与训练引擎，纯 CPU 运行，零 Python 且零 PyTorch 依赖。

> 所有 Python 代码（`little_ocr/`、`tests/`、`pyproject.toml`）均已移除；此前的 Python 基线已冻结在 Git 标签 `v2-python-baseline-frozen`。

- **端到端 CPU 技术栈（总计 `3.91 MiB`）。** 组合 `56.3K` 参数的 `.ldet` 检测器（`~100 KiB`）、`1.52M` 参数的 `.locr` Nano-Wide ViT 编码器、`1.29M` 参数的 `.q8pack` 原型表（`10,084` 类）以及可选的 `64.6 KiB` 行上下文适配器。
- **原生 Rust 工作区与 Vulkan 1.3 训练器。** 7 个 crate（`ocr-formats`、`ocr-ffi`、`ocr-infer`、`ocr-det`、`ocr-render`、`ocr-train`、`ocr-cli`）编译为单个 `little-ocr` 二进制文件，内置纯 Rust `little-vk` GPU 训练。

直接运行 `little-ocr` 或在 Rust 中链接 `ocr-infer`，即可在 CPU 上以毫秒级延迟完成泛中日韩检测、识别、评测、导出与训练 ♡

<p align="center"><img src="docs/neko_walkthrough.gif" alt="little-ocr 识别汉字猫的五阶段流程动图：依次展示屏幕裁剪输入、ocr-det 文本检测、8x8 分块网格、带二维相对位置注意力的 4 层 Nano-Wide ViT 以及 .q8pack CosFace 原型检索。" width="860"></p>

## 为什么 2.88M 参数能在 CPU 上读懂 10,084 个 CJK 字符 (´ ˘ `)

多数 CJK OCR 方案依赖 Python 或 ONNX Runtime，动辄需要数十至数百 MB 权重。`little-ocr` 将结构设计、量化策略与运行时协同优化，把完整的检测与识别栈压缩进 **`2.88M` 参数（`3.91 MiB`）**：

1. **零框架税。** 纯 Rust 搭配运行时校验的 `little-gemm` AVX2 内核，让 CPU 周期全部投入矩阵计算，省去解释器胶水与图运行时开销（`~264–277 ch/s`，`~3.61 MB` 内存）。
2. **因子化 CosFace + `.q8pack`。** 用 `1.52M` 参数 ViT 将 `32×32` 切片编码为 `128-D` 单位向量，再通过单次 AVX2 GEMM 与 `10,084` 个 Q8 原型（`136 B/类`）点积，省去沉重的自回归解码器；解耦原型表支持按区切包（`jp_core`、`jp_extended`、`zh_sc`、`zh_tc`、`pan_cjk_10k`）或免重训零样本扩字。
3. **L2 缓存级检测器（`56.3K` 参数）。** `~100 KiB` 的 Q8 MobileNet-FPN `.ldet` 模型可常驻 CPU L2 缓存（`640×360` 仅 `48.8 ms`），结合动态宽高比分块（`detect_tiled`）与多边形掩码裁剪，保留密集文本与小字的清晰边缘。
4. **二维分解 `rel_pos` + `64.6 KiB` 行上下文适配器。** 分解式 `rel_pos_h`/`rel_pos_w` 偏置（仅 `+3.56 KiB`）令 ViT 注意力对裁剪抖动保持平移不变性；可选的 `64.6 KiB` 双向行上下文适配器专门消解易混字（`I/l/1`、`ー/一`、`っ/つ`）。
5. **设备常驻 Vulkan 1.3 QAT（`little-vk`）。** 纯 Rust 字形合成直连 GPU 训练（RX 6600 约 `~2,180–2,430 smp/s`），内置 Q8/T2 STE 量化感知训练、Model EMA 与非对称 KL 蒸馏，让量化权重在零 Python 环境下*直接于量化约束内*收敛。

## 架构概览

<p align="center"><img src="docs/architecture.zh-CN.png" alt="little-ocr 架构总览图：顶部为从输入图像经 ocr-det 文本检测与 ocr-infer 字符识别的 CPU 推理管线，中部为 .ldet、.locr 与 .q8pack 本地二进制制品，底部为从 ocr-render 字形合成到 ocr-train 与 little-vk 的原生 Vulkan 1.3 训练管线。" width="860"></p>

### 模型宽度

| 架构 | `hidden` | `heads` | `ffn` | `embed_dim` | `.locr` 体积（`t2` / `q8`） |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `nano` | `128` | `4` | `256` | `128` | `230 KB` / — |
| `nano_wide` | `192` | `6` | `384` | `128` | `668 KB` / `1.75 MB` |
| `base` | `256` | `8` | `512` | `128` | — |

### 发行版 [`v1.2`](https://github.com/stellarie/little-ocr/releases/tag/v1.2) 体积与吞吐

| 指标 | 数值 |
| :--- | :--- |
| 磁盘占用（`.locr` + `.q8pack`） | **`3.76 MiB`**（含 `.ldet` 与行上下文适配器共 `3.91 MiB`） |
| 推理内存（`ocr-infer`） | **`~3.61 MB`** |
| 词表覆盖 | **`10,084`** 类 CJK、假名、标点与 ASCII |
| 识别吞吐（CPU AVX2，`little-gemm`） | **`~264–277 ch/s`** |
| 检测延迟（`ocr-det`，`.ldet` @ `640×360` CPU） | **`48.8 ms`** |
| Vulkan 1.3 训练吞吐（`little-vk`，RX 6600） | **`~2,180–2,430 smp/s`** |

## 可复现评测

使用本地字体生成内置的 1,500 条 5 领域合成评测池并在 CPU 上直接评测，也可将 `--dir` 指向任意自定义标注数据集目录：

```bash
# 1. 生成 1,500 条 5 领域评测池（每领域 300 条）
native/target/release/little-ocr gen-mixed-bench \
  --out bench_pool \
  --q8pack models/pan_cjk_10k.q8pack \
  --fonts data/fonts

# 2. 在 CPU 上评测轮换抽取的 300 条样本（或将 --dir 指向自有数据集）
native/target/release/little-ocr bench \
  --locr models/little_ocr_v2_nano_wide.locr \
  --q8pack models/pan_cjk_10k.q8pack \
  --dir bench_pool \
  --sample 300
```

| 领域 | 评测范围 |
| :--- | :--- |
| `kanken` | 汉字检定分级词组（10 级至 1 级） |
| `wiki` | 分级日语与中文百科文本 |
| `aozora` | 青空文库文学散文与旧字体文本 |
| `vn` | 视觉小说对话框、描边与多样背景 |
| `hard` | 竖排、倾斜、低对比度与压力排版文本 |

### 检测与识别示例

<p align="center"><img src="docs/samples_showcase.png" alt="little-ocr 覆盖五个评测领域（kanken、wiki、aozora、vn、hard）的端到端检测与识别示例，展示 ocr-det 检测框与 ocr-infer 100% 精确识别输出。" width="860"></p>

基于公开 Steam 商店视觉小说截图的真实端到端检测与识别结果（CPU 运行 `ocr-det` + `ocr-infer`）：

<p align="center"><img src="docs/vn_real_showcase.png" alt="little-ocr 在日文、简体中文与繁体中文公开 Steam 视觉小说截图上的真实检测框与 100% 精确识别输出示例。" width="860"></p>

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

### 2. 运行工作区测试

```bash
cd native && cargo test --release --workspace
```

Cargo 会运行工作区的单元测试与集成测试套件。

### 3. 从图像读取文本

```bash
native/target/release/little-ocr read image.png \
  --det det_q8.ldet \
  --locr model.locr \
  --q8pack pack.q8pack
```

当 `model.locr` 同目录下存在 `context_adapter.bin`（或 `context_adapter_v2.bin`）时，`little-ocr read` 会默认自动加载（可传 `--no-context-adapter` 禁用、`--json` 输出结构化 JSON，或 `--overlay out.png` 绘制 `#e0679a` 检测框）。

## 工作区与 API

### 原生 Rust crate（`native/Cargo.toml`）

| Crate | 功能说明 |
| :--- | :--- |
| `ocr-formats` | `.locr`（`fp32` / `t2` / `q8`）、`.q8pack` 与 `TaxonomyRegistry` 的二进制读写解析库。 |
| `ocr-ffi` | 面向 `little_gemm.dll` / `liblittle_gemm.so` 的运行时校验动态 FFI。 |
| `ocr-det` | 原生 `.ldet` Q8 MobileNet-FPN 文本检测器，支持动态宽高比分块（`detect_tiled`）与多边形掩码裁剪。 |
| `ocr-infer` | `StandaloneRecogniser` CPU 推理运行时，支持 AVX2 行级批推理（`~264–277 ch/s`，`~3.61 MB` 内存）与日语连续性先验。 |
| `ocr-render` | 基于 `ab_glyph` + `rayon` 的实时字形与场景渲染器，用于训练与评测集生成。 |
| `ocr-train` | 原生 `Nano-Wide` 训练器，支持 Vulkan 1.3（`little-vk`）、Q8/T2 STE QAT、Model EMA 与非对称 KL 蒸馏。 |
| `ocr-cli` | 单个原生 CLI 二进制 `little-ocr`，提供 `read`、`train`、`bench`、`gen-mixed-bench` 与 `export` 子命令。 |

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

运行工作区测试套件：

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
