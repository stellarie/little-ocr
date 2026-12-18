# Ternary OCR recogniser spike: report

Date: 2026-11-09
Task record: `~/notes/blackboard/little-ocr-t2-recogniser-spike.md`
Base revisions: chibipop `8ddeca3`, little-infer gemm `0825e7e`, vulkan `d8df812`

## Verdict

**Inconclusive. The spike stopped before it measured a ternary result.**

The question was whether a ternary model can recognise Japanese characters well
enough to replace the meikiocr recogniser in chibipop. The experiment needs two
arms: arm A in fp32 as a control, arm B in ternary. **Arm B never ran.**

The spike stops by choice, not by failure. The findings below cost one day and
made the remaining cost clear. Section "Cost to finish" states that cost.

Do not read this report as evidence against ternary. It contains no ternary
accuracy number.

## What the spike settled

These findings hold whatever happens to the ternary question.

### 1. The meikiocr models cannot move to little-gemm or little-vk

A protobuf parse of the three committed ONNX graphs counts:

| Model | Conv | MatMul | GridSample | Softmax | Resize | TopK |
|---|---|---|---|---|---|---|
| `detect.v0.1.960x544` | 102 | 66 | 9 | 11 | 2 | 3 |
| `rec.v0.960x32` | 102 | 66 | 9 | 11 | 2 | 3 |
| `rec.v0.vertical.32x480` | 53 | 66 | 6 | 11 | 1 | 3 |

All three are deformable-attention detectors. Both recognisers output
`char_codes` i32[N,Q], `boxes` f32[N,Q,4], and `scores` f32[N,Q]. They detect
characters. They do not transcribe.

little-gemm and little-vk provide none of `Conv`, `GridSample`, `Resize`,
`TopK`, or `LayerNorm`. A port is impossible. Any replacement needs a new model,
trained from scratch.

### 2. little-gemm's public API is narrower than the plan assumed

`gemm/include/little_gemm.h` exports GEMM, GEMV, packing, quantisation, grouped
MoE, and probes. It exports no normalisation, no activation, no softmax, and no
attention. RMSNorm and SwiGLU are little-vk **shaders**, not little-gemm
functions.

A CPU inference path must therefore write RMSNorm, SwiGLU, softmax, and the
attention assembly itself. Attention score matmuls multiply activations by
activations, so they have no packed ternary weight and must use
`little_f32_gemm`.

"Runs on little-gemm" can only ever mean "its linear layers do".

### 3. Dropping ONNX Runtime does not follow from a recogniser replacement

The detector needs `Conv`, `GridSample`, and `Resize`. little-vk would have to
grow those kernels first. Until then `ort` stays in the chibipop tree even if
the recogniser changes.

The original framing of this work claimed otherwise. That claim was wrong.

### 4. The chibipop OCR corpus is far smaller than its file count

`crates/chibipop-linux/tests/fixtures/ocr-corpus/` holds 152 crops and 1854
character cells. Measured:

- **268 cells are byte-distinct**, which is 14.5 percent. One cell repeats 28 times.
- 77 distinct characters. The median class has **2** distinct images.
- 233 cells carry inverted ink, which is 12.6 percent. Every one comes from
  the `outlined` slice.
- The corpus derives 136 of its 152 crops from a few base lines by masking.

A score over this corpus is a smoke test, not a measurement. Quoting 1854 as a
sample count is fake precision.

### 5. The architecture and the 32 by 32 cell are not the limit

Two probes establish this.

A memorisation probe fits 512 cells with the full 6628-wide head and reaches
93.4 percent train accuracy, with loss falling from 8.96 to 0.30. No structural defect exists.

A class-count ladder at equal exposure, 150 samples per class:

| Classes | Steps | Loss against prior | Held-out | Times chance |
|---|---|---|---|---|
| 50 | 117 | -0.154 | 4.83 % | 2.4 |
| 200 | 469 | -0.076 | 0.79 % | 1.6 |
| 800 | 1875 | -1.752 | 8.18 % | 65.4 |

800 classes beat 50 and 200 at equal exposure. The class count does not degrade
the result, and the 32 by 32 cell resolves the glyphs.

### 6. The training recipe needs a schedule that completes

The stage 2 run reached chance after 12427 steps. Three probes isolate the
cause, and it is not the obvious candidate.

| Candidate | Verdict | Evidence |
|---|---|---|
| Gradient clip at 1.0 | Cleared | Clip off matches clip 1.0. Final gradient norm is 0.45, below the clip |
| Weight decay | Cleared | 93.36 % against 93.55 % train accuracy |
| Learning rate too low | Cleared | 3e-3 collapses to 1.95 %. No headroom upward |
| Class count | Cleared | See finding 5 |
| Schedule, batch, exposure | **The cause** | See the table below |

| Run | Classes | Steps | Samples per class | Batch | Schedule | Result |
|---|---|---|---|---|---|---|
| diag1 | 50 | 744 | 476 | 32 | Complete | 49.7 % |
| probe 3 | 800 | 1875 | 150 | 64 | Complete | 65x chance |
| stage 2 | 6628 | 12427 | 60 | 32 | 17 % through | chance |
| probe 2 | 6628 | 1500 | 7 | 32 | Complete | chance |

A model 17 percent through a cosine schedule has not annealed. Its argmax
accuracy does not compare to a finished model's.

## What the spike did not answer

- **The ternary accuracy.** No arm B number exists.
- **The arm A against arm B gap.** This was the deliverable. It is absent.
- **Whether t2 weights round trip through `little_t2_gemm`.** W003 never ran.
- **Per-character latency through little-gemm.** W003 never ran.
- **Box fit and hit-scan.** A classifier receives a box. The production trait
  requires the engine to emit one. This was always out of scope, and it stays
  unproven.

## Cost to finish

Match the recipe that works at 800 classes, at the full class count.

| Item | Value |
|---|---|
| Classes | 6628 |
| Samples per class | 150 |
| Batch | 64 |
| Steps | 15534, with a cosine schedule that completes |
| Measured rate | 110 samples per second on 8 threads |
| Cost per arm | About 2.5 hours |
| **Cost for the pair** | **About 5 hours** |

Hardware: Ryzen 7 5700G, 8 cores. Use 8 threads, not 16. The kernel is
memory-bound and SMT measured slower.

The expected absolute accuracy is modest, near the 8 percent that 800 classes
reached. The deliverable is the **gap**, not the absolute score.

W003 follows at a much smaller cost, because `little-infer/train/export_t2.py`
already proves a torch-against-`little_t2_gemm` parity check for a decoder.

## Recommendation

Three outcomes are reachable from here.

1. **Finish the spike.** 5 hours gives the gap, which is the one number the
   spike was built to produce. The data, the model, the evaluation harness, and
   the erosion control are all built and verified.
2. **Stop here.** Findings 1 to 4 already change what chibipop plans next.
   They are the expensive half to discover, and this report records them.
3. **Re-scope.** The recogniser is the easy half. The detector needs conv and
   `GridSample` kernels in little-vk, which is a separate project. Decide
   on that project before you spend more on the recogniser.

Option 1 is cheap relative to what it answers. Option 3 is the question that
decides whether option 1 matters.

## Artifacts

| Path | Contents |
|---|---|
| `little_ocr/` | Source: classes, fonts, render, corpus, load, model, quant, train, eval |
| `data/synthetic/` | 477160 cells, 6628 classes, 33 fonts, 5 lineages, split by lineage |
| `data/synthetic_noerode/heldout/` | The erosion control, 79480 cells |
| `data/real/` | 1854 cells from the chibipop corpus, plus a 268-row dedup index |
| `runs/stage1/`, `runs/diag1/` | 50-class smoke and diagnostic runs |
| `runs/stage2/armA.json` | Arm A epoch 1, stopped |

Data and runs total 732 MB and stay out of git.

Nothing under `E:\projects\chibipop` changed at any point.

## Corrections made during this work

Recorded because each one shaped a decision.

1. The plan said about 3000 classes. The real count is 6628. JIS level 1 holds
  2965 kanji and level 2 holds 3390.
2. The plan said the model stays inside little-gemm's op set, naming RMSNorm and
  SwiGLU. Those are little-vk shaders. See finding 2.
3. Review round 1 counted 272 inverted real cells with a border-against-centre
  test. The true count is 233. The test gave 39 false positives, every one a
  cell whose glyph touches the border.
4. Review round 4 named the gradient clip as the cause of the stage 2 failure,
  from a gradient norm measured while memorising 512 cells. Probe 2 cleared the
  clip. A gradient norm from a memorisation probe does not predict the real task.
5. The arm A kill criterion required epoch 1 to beat chance. That criterion
  judged a model 17 percent through its schedule by a finished model's standard.
  It was wrong, and it stopped a run that may have been healthy.
