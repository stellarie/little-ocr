"""Zero-PyTorch pure-NumPy standalone runtime for little-det (.ldet)."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np

from .export import QMAX, load_ldet
from .postprocess import DetectedLineRegion, extract_lines


def _silu(x: np.ndarray) -> np.ndarray:
    return x * (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def _rmsnorm2d(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """Channel-wise RMSNorm for CHW feature maps."""
    rms = 1.0 / np.sqrt(np.mean(x * x, axis=0, keepdims=True) + np.float32(eps))
    return (x * rms * weight.reshape(-1, 1, 1)).astype(np.float32, copy=False)


def _act_int8_chw(x: np.ndarray) -> np.ndarray:
    """Per-pixel symmetric int8 activation quantize+dequantize matching act_int8_ste."""
    amax = np.abs(x).max(axis=0, keepdims=True)
    safe = np.where(amax > 0.0, amax, np.float32(1.0))
    codes = np.clip(np.rint(x * (np.float32(QMAX) / safe)), -np.float32(QMAX), np.float32(QMAX))
    return (codes * (amax / np.float32(QMAX))).astype(np.float32, copy=False)


def _conv2d_3x3(x: np.ndarray, weight: np.ndarray, stride: int = 1, padding: int = 1) -> np.ndarray:
    """Standard 3x3 Conv2d (groups=1, no bias) on CHW float32 array."""
    c_in, h, w = x.shape
    c_out = weight.shape[0]
    h_out = (h + 2 * padding - 3) // stride + 1
    w_out = (w + 2 * padding - 3) // stride + 1

    if padding > 0:
        xp = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant")
    else:
        xp = x

    cols = np.empty((c_in * 9, h_out * w_out), dtype=np.float32)
    idx = 0
    for kh in range(3):
        ys = slice(kh, kh + h_out * stride, stride)
        for kw in range(3):
            xs = slice(kw, kw + w_out * stride, stride)
            cols[idx * c_in : (idx + 1) * c_in] = xp[:, ys, xs].reshape(c_in, h_out * w_out)
            idx += 1

    # Reorder weight from [C_out, C_in, 3, 3] -> [C_out, 9, C_in] -> [C_out, 9 * C_in]
    w_mat = np.transpose(weight, (0, 2, 3, 1)).reshape(c_out, 9 * c_in)
    out = w_mat @ cols
    return out.reshape(c_out, h_out, w_out)


def _dw_conv2d_3x3(
    x: np.ndarray,
    weight: np.ndarray,
    stride: int = 1,
    dilation: int = 1,
) -> np.ndarray:
    """Depthwise 3x3 Conv2d (groups=C, padding=dilation, no bias) on CHW float32 array."""
    c, h, w = x.shape
    pad = dilation
    h_out = (h + 2 * pad - (2 * dilation + 1)) // stride + 1
    w_out = (w + 2 * pad - (2 * dilation + 1)) // stride + 1

    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
    out = np.zeros((c, h_out, w_out), dtype=np.float32)
    for kh in range(3):
        y0 = kh * dilation
        ys = slice(y0, y0 + h_out * stride, stride)
        for kw in range(3):
            x0 = kw * dilation
            xs = slice(x0, x0 + w_out * stride, stride)
            out += weight[:, 0, kh, kw][:, None, None] * xp[:, ys, xs]
    return out


def _conv1x1(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    quantize_act_int8: bool = False,
) -> np.ndarray:
    """1x1 Conv2d on CHW float32 array with optional per-pixel int8 activation STE."""
    if quantize_act_int8:
        x = _act_int8_chw(x)
    c_in, h, w = x.shape
    c_out = weight.shape[0]
    w2d = weight.reshape(c_out, c_in)
    out = (w2d @ x.reshape(c_in, h * w)).reshape(c_out, h, w)
    if bias is not None:
        out = out + bias.reshape(c_out, 1, 1)
    return out


def _bilinear_upsample(x: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear interpolation matching torch.nn.functional.interpolate(align_corners=False)."""
    _, in_h, in_w = x.shape
    if in_h == out_h and in_w == out_w:
        return x

    scale_y = np.float32(in_h) / np.float32(out_h)
    coord_y = (np.arange(out_h, dtype=np.float32) + np.float32(0.5)) * scale_y - np.float32(0.5)
    coord_y = np.clip(coord_y, np.float32(0.0), np.float32(in_h - 1))
    y0 = np.floor(coord_y).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    wy1 = (coord_y - y0).astype(np.float32)
    wy0 = np.float32(1.0) - wy1

    scale_x = np.float32(in_w) / np.float32(out_w)
    coord_x = (np.arange(out_w, dtype=np.float32) + np.float32(0.5)) * scale_x - np.float32(0.5)
    coord_x = np.clip(coord_x, np.float32(0.0), np.float32(in_w - 1))
    x0 = np.floor(coord_x).astype(np.int64)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wx1 = (coord_x - x0).astype(np.float32)
    wx0 = np.float32(1.0) - wx1

    tmp = wy0[None, :, None] * x[:, y0, :] + wy1[None, :, None] * x[:, y1, :]
    out = wx0[None, None, :] * tmp[:, :, x0] + wx1[None, None, :] * tmp[:, :, x1]
    return out.astype(np.float32, copy=False)


class StandaloneDetector:
    """Zero-PyTorch pure-NumPy runtime for ``.ldet`` exported LittleDet models."""

    def __init__(self, ldet_path: str | Path) -> None:
        self.ldet_path = Path(ldet_path)
        self.file_bytes = self.ldet_path.stat().st_size
        self.header, self.tensors = load_ldet(self.ldet_path)
        self.config: dict[str, Any] = self.header["config"]
        self.eps: float = float(self.config.get("eps", 1e-6))
        self.out_stride: int = int(self.config.get("out_stride", 2))
        self.expand_ratio: int = int(self.config.get("expand_ratio", 2))
        self.stage_channels: tuple[int, int, int] = tuple(self.config["stage_channels"])
        self.stage_blocks: tuple[int, int, int] = tuple(self.config["stage_blocks"])
        self.stem_channels: int = int(self.config["stem_channels"])

        self._tensor_formats: dict[str, str] = {
            entry["name"]: entry["format"] for entry in self.header["tensors"]
        }

    def _is_t2(self, weight_name: str) -> bool:
        return self._tensor_formats.get(weight_name) == "t2"

    def _run_dwsep_block(
        self,
        x: np.ndarray,
        prefix: str,
        in_ch: int,
        out_ch: int,
        stride: int,
        dilation: int,
    ) -> np.ndarray:
        use_residual = stride == 1 and in_ch == out_ch
        mid_ch = in_ch * self.expand_ratio

        h = x
        if mid_ch != in_ch:
            ew = f"{prefix}.expand.0.weight"
            h = _conv1x1(h, self.tensors[ew], quantize_act_int8=self._is_t2(ew))
            h = _rmsnorm2d(h, self.tensors[f"{prefix}.expand.1.weight"], self.eps)
            h = _silu(h)

        h = _dw_conv2d_3x3(h, self.tensors[f"{prefix}.dw.0.weight"], stride=stride, dilation=dilation)
        h = _rmsnorm2d(h, self.tensors[f"{prefix}.dw.1.weight"], self.eps)
        h = _silu(h)

        pw = f"{prefix}.project.0.weight"
        h = _conv1x1(h, self.tensors[pw], quantize_act_int8=self._is_t2(pw))
        h = _rmsnorm2d(h, self.tensors[f"{prefix}.project.1.weight"], self.eps)

        if use_residual:
            h = h + x
        return h

    def _run_stage(
        self,
        x: np.ndarray,
        stage_name: str,
        in_ch: int,
        out_ch: int,
        num_blocks: int,
        dilate_last: bool,
    ) -> np.ndarray:
        h = x
        for idx in range(num_blocks):
            stride = 2 if idx == 0 else 1
            dilation = 2 if (dilate_last and idx == num_blocks - 1) else 1
            blk_in = in_ch if idx == 0 else out_ch
            h = self._run_dwsep_block(
                h,
                f"{stage_name}.{idx}",
                in_ch=blk_in,
                out_ch=out_ch,
                stride=stride,
                dilation=dilation,
            )
        return h

    def _run_fpn_fuse(self, x: np.ndarray, prefix: str) -> np.ndarray:
        h = _dw_conv2d_3x3(x, self.tensors[f"{prefix}.dw.weight"], stride=1, dilation=1)
        pw = f"{prefix}.pw.weight"
        h = _conv1x1(h, self.tensors[pw], quantize_act_int8=self._is_t2(pw))
        h = _rmsnorm2d(h, self.tensors[f"{prefix}.norm.weight"], self.eps)
        return _silu(h)

    def predict_chw(self, x_chw: np.ndarray) -> np.ndarray:
        """Run forward pass on a ``[3, H, W]`` float32 tensor -> ``[4, H_out, W_out]`` float32."""
        x = np.asarray(x_chw, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError(f"Expected [C, H, W] input, got shape {x.shape}")

        # Stem
        s0 = _conv2d_3x3(x, self.tensors["stem.0.weight"], stride=2, padding=1)
        s0 = _rmsnorm2d(s0, self.tensors["stem.1.weight"], self.eps)
        s0 = _silu(s0)

        # Backbone stages
        c1, c2, c3 = self.stage_channels
        b1, b2, b3 = self.stage_blocks
        s1 = self._run_stage(s0, "stage1", self.stem_channels, c1, b1, dilate_last=False)
        s2 = self._run_stage(s1, "stage2", c1, c2, b2, dilate_last=False)
        s3 = self._run_stage(s2, "stage3", c2, c3, b3, dilate_last=True)

        # FPN
        p3 = _conv1x1(s3, self.tensors["lat3.weight"], quantize_act_int8=self._is_t2("lat3.weight"))
        lat2 = _conv1x1(s2, self.tensors["lat2.weight"], quantize_act_int8=self._is_t2("lat2.weight"))
        p2 = self._run_fpn_fuse(lat2 + _bilinear_upsample(p3, s2.shape[1], s2.shape[2]), "fuse2")

        lat1 = _conv1x1(s1, self.tensors["lat1.weight"], quantize_act_int8=self._is_t2("lat1.weight"))
        p1 = self._run_fpn_fuse(lat1 + _bilinear_upsample(p2, s1.shape[1], s1.shape[2]), "fuse1")

        if self.out_stride == 2:
            skip = _conv1x1(
                s0,
                self.tensors["stem_skip.weight"],
                quantize_act_int8=self._is_t2("stem_skip.weight"),
            )
            feat = _bilinear_upsample(p1, s0.shape[1], s0.shape[2]) + skip
        else:
            feat = p1

        # Head
        h = _dw_conv2d_3x3(feat, self.tensors["head_dw.weight"], stride=1, dilation=1)
        h = _rmsnorm2d(h, self.tensors["head_norm.weight"], self.eps)
        h = _silu(h)
        out = _conv1x1(
            h,
            self.tensors["head_pw.weight"],
            bias=self.tensors["head_pw.bias"],
            quantize_act_int8=False,
        )
        return out

    def predict(self, image_rgb_u8: np.ndarray) -> np.ndarray:
        """Predict 4-channel logits from an ``[H, W, 3]`` uint8 RGB image."""
        arr = np.asarray(image_rgb_u8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected [H, W, 3] RGB image, got shape {arr.shape}")
        x_chw = np.transpose(arr.astype(np.float32) / np.float32(255.0), (2, 0, 1))
        return self.predict_chw(x_chw)

    def detect(
        self,
        image_rgb_u8: np.ndarray,
        kernel_thresh: float = 0.5,
        mask_thresh: float = 0.5,
        min_area: int = 4,
    ) -> list[DetectedLineRegion]:
        """Run end-to-end detection and post-processing on an ``[H, W, 3]`` uint8 RGB image."""
        pred = self.predict(image_rgb_u8)
        return extract_lines(
            pred,
            out_stride=self.out_stride,
            kernel_thresh=kernel_thresh,
            mask_thresh=mask_thresh,
            min_area=min_area,
        )

    def memory_footprint_bytes(self) -> dict[str, int]:
        """Report serialized .ldet size and in-memory unpacked tensor footprint."""
        unpacked_bytes = sum(int(t.nbytes) for t in self.tensors.values())
        fp32_disk = 0
        q8_disk = 0
        t2_disk = 0
        for entry in self.header["tensors"]:
            fmt = entry["format"]
            if fmt == "fp32":
                fp32_disk += int(entry["nbytes"])
            elif fmt == "q8":
                q8_disk += int(entry["codes_nbytes"]) + int(entry["scales_nbytes"])
            elif fmt == "t2":
                t2_disk += int(entry["packed_nbytes"]) + int(entry["scales_nbytes"])
        return {
            "file_bytes": int(self.file_bytes),
            "unpacked_weights_bytes": unpacked_bytes,
            "fp32_disk_bytes": fp32_disk,
            "q8_disk_bytes": q8_disk,
            "t2_disk_bytes": t2_disk,
        }

    def benchmark(
        self,
        width: int = 640,
        height: int = 360,
        iters: int = 3,
        warmup: int = 1,
    ) -> dict[str, float]:
        """Benchmark pure-NumPy inference latency on a synthetic RGB image."""
        rng = np.random.default_rng(0)
        dummy = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        for _ in range(max(0, warmup)):
            self.predict(dummy)

        times_ms: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            self.predict(dummy)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_ms = float(np.mean(times_ms))
        min_ms = float(np.min(times_ms))
        return {
            "width": float(width),
            "height": float(height),
            "mean_ms": mean_ms,
            "min_ms": min_ms,
            "fps": 1000.0 / mean_ms if mean_ms > 0.0 else 0.0,
        }
