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

        # Pre-reshaped weight views to avoid per-call transpose/reshape overhead.
        stem_w = self.tensors["stem.0.weight"]
        self._stem_w_mat: np.ndarray = np.ascontiguousarray(
            np.transpose(stem_w, (0, 2, 3, 1)).reshape(stem_w.shape[0], -1)
        )
        self._w1x1: dict[str, np.ndarray] = {}
        self._dw_w: dict[str, np.ndarray] = {}
        self._norm_w: dict[str, np.ndarray] = {}
        for name, tensor in self.tensors.items():
            if tensor.ndim == 4 and tensor.shape[2] == 1 and tensor.shape[3] == 1:
                self._w1x1[name] = np.ascontiguousarray(tensor.reshape(tensor.shape[0], tensor.shape[1]))
            if tensor.ndim == 4 and tensor.shape[1] == 1 and tensor.shape[2] == 3 and tensor.shape[3] == 3:
                self._dw_w[name] = np.ascontiguousarray(tensor[:, 0, :, :])
            if name.endswith(".weight") and tensor.size == max(tensor.shape):
                self._norm_w[name] = tensor.reshape(-1, 1, 1)
        self._head_bias: np.ndarray = self.tensors["head_pw.bias"].reshape(-1, 1, 1)

        # Reusable scratch buffers keyed by (role, shape) and upsample grid cache.
        self._scratch: dict[tuple[str, tuple[int, ...]], np.ndarray] = {}
        self._upsample_cache: dict[
            tuple[int, int, int, int],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}

    def _get_buf(self, key: str, shape: tuple[int, ...]) -> np.ndarray:
        buf_key = (key, shape)
        buf = self._scratch.get(buf_key)
        if buf is None:
            buf = np.empty(shape, dtype=np.float32)
            self._scratch[buf_key] = buf
        return buf

    def _is_t2(self, weight_name: str) -> bool:
        return self._tensor_formats.get(weight_name) == "t2"

    def _silu_inplace(self, x: np.ndarray) -> np.ndarray:
        tmp = self._get_buf("elem_tmp", x.shape)
        np.clip(x, np.float32(-60.0), np.float32(60.0), out=tmp)
        np.negative(tmp, out=tmp)
        np.exp(tmp, out=tmp)
        tmp += np.float32(1.0)
        np.divide(x, tmp, out=x)
        return x

    def _rmsnorm2d_inplace(self, x: np.ndarray, weight_name: str) -> np.ndarray:
        tmp = self._get_buf("elem_tmp", x.shape)
        np.multiply(x, x, out=tmp)
        inv_rms = np.mean(tmp, axis=0, keepdims=True)
        inv_rms += np.float32(self.eps)
        np.sqrt(inv_rms, out=inv_rms)
        np.divide(np.float32(1.0), inv_rms, out=inv_rms)
        x *= inv_rms
        x *= self._norm_w[weight_name]
        return x

    def _act_int8_chw_cached(self, x: np.ndarray) -> np.ndarray:
        tmp = self._get_buf("act_q", x.shape)
        np.abs(x, out=tmp)
        amax = tmp.max(axis=0, keepdims=True)
        safe = np.where(amax > np.float32(0.0), amax, np.float32(1.0))
        scale_to_q = np.float32(QMAX) / safe
        np.multiply(x, scale_to_q, out=tmp)
        np.rint(tmp, out=tmp)
        np.clip(tmp, np.float32(-QMAX), np.float32(QMAX), out=tmp)
        tmp *= amax / np.float32(QMAX)
        return tmp

    def _stem_conv3x3(self, x: np.ndarray) -> np.ndarray:
        c_in, h, w = x.shape
        h_out = (h + 2 - 3) // 2 + 1
        w_out = (w + 2 - 3) // 2 + 1
        xp = self._get_buf("stem_pad", (c_in, h + 2, w + 2))
        xp.fill(0.0)
        xp[:, 1 : 1 + h, 1 : 1 + w] = x

        cols = self._get_buf("stem_cols", (c_in * 9, h_out * w_out))
        idx = 0
        for kh in range(3):
            ys = slice(kh, kh + h_out * 2, 2)
            for kw in range(3):
                xs = slice(kw, kw + w_out * 2, 2)
                cols[idx * c_in : (idx + 1) * c_in] = xp[:, ys, xs].reshape(c_in, h_out * w_out)
                idx += 1

        out = self._stem_w_mat @ cols
        return out.reshape(self._stem_w_mat.shape[0], h_out, w_out)

    def _dw_conv3x3_cached(
        self,
        x: np.ndarray,
        weight_name: str,
        stride: int = 1,
        dilation: int = 1,
    ) -> np.ndarray:
        c, h, w = x.shape
        pad = dilation
        h_out = (h + 2 * pad - (2 * dilation + 1)) // stride + 1
        w_out = (w + 2 * pad - (2 * dilation + 1)) // stride + 1

        xp = self._get_buf("dw_pad", (c, h + 2 * pad, w + 2 * pad))
        xp.fill(0.0)
        xp[:, pad : pad + h, pad : pad + w] = x

        out = np.zeros((c, h_out, w_out), dtype=np.float32)
        tmp = self._get_buf("dw_tmp", (c, h_out, w_out))
        dw_w = self._dw_w[weight_name]
        for kh in range(3):
            y0 = kh * dilation
            ys = slice(y0, y0 + h_out * stride, stride)
            for kw in range(3):
                x0 = kw * dilation
                xs = slice(x0, x0 + w_out * stride, stride)
                np.multiply(xp[:, ys, xs], dw_w[:, kh, kw][:, None, None], out=tmp)
                np.add(out, tmp, out=out)
        return out

    def _conv1x1_cached(
        self,
        x: np.ndarray,
        weight_name: str,
        bias: np.ndarray | None = None,
    ) -> np.ndarray:
        if self._is_t2(weight_name):
            x = self._act_int8_chw_cached(x)
        c_in, h, w = x.shape
        w2d = self._w1x1[weight_name]
        out = (w2d @ x.reshape(c_in, h * w)).reshape(w2d.shape[0], h, w)
        if bias is not None:
            out += bias
        return out

    def _bilinear_upsample_cached(self, x: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        _, in_h, in_w = x.shape
        if in_h == out_h and in_w == out_w:
            return x
        key = (in_h, in_w, out_h, out_w)
        cached = self._upsample_cache.get(key)
        if cached is None:
            scale_y = np.float32(in_h) / np.float32(out_h)
            coord_y = (np.arange(out_h, dtype=np.float32) + np.float32(0.5)) * scale_y - np.float32(0.5)
            coord_y = np.clip(coord_y, np.float32(0.0), np.float32(in_h - 1))
            y0 = np.floor(coord_y).astype(np.int64)
            y1 = np.minimum(y0 + 1, in_h - 1)
            wy1 = (coord_y - y0).astype(np.float32)[None, :, None]
            wy0 = (np.float32(1.0) - (coord_y - y0).astype(np.float32))[None, :, None]

            scale_x = np.float32(in_w) / np.float32(out_w)
            coord_x = (np.arange(out_w, dtype=np.float32) + np.float32(0.5)) * scale_x - np.float32(0.5)
            coord_x = np.clip(coord_x, np.float32(0.0), np.float32(in_w - 1))
            x0 = np.floor(coord_x).astype(np.int64)
            x1 = np.minimum(x0 + 1, in_w - 1)
            wx1 = (coord_x - x0).astype(np.float32)[None, None, :]
            wx0 = (np.float32(1.0) - (coord_x - x0).astype(np.float32))[None, None, :]
            cached = (y0, y1, wy0, wy1, x0, x1, wx0, wx1)
            self._upsample_cache[key] = cached
        else:
            y0, y1, wy0, wy1, x0, x1, wx0, wx1 = cached

        tmp = wy0 * x[:, y0, :] + wy1 * x[:, y1, :]
        out = wx0 * tmp[:, :, x0] + wx1 * tmp[:, :, x1]
        return out.astype(np.float32, copy=False)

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
            h = self._conv1x1_cached(h, f"{prefix}.expand.0.weight")
            h = self._rmsnorm2d_inplace(h, f"{prefix}.expand.1.weight")
            h = self._silu_inplace(h)

        h = self._dw_conv3x3_cached(h, f"{prefix}.dw.0.weight", stride=stride, dilation=dilation)
        h = self._rmsnorm2d_inplace(h, f"{prefix}.dw.1.weight")
        h = self._silu_inplace(h)

        h = self._conv1x1_cached(h, f"{prefix}.project.0.weight")
        h = self._rmsnorm2d_inplace(h, f"{prefix}.project.1.weight")

        if use_residual:
            h += x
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
        h = self._dw_conv3x3_cached(x, f"{prefix}.dw.weight", stride=1, dilation=1)
        h = self._conv1x1_cached(h, f"{prefix}.pw.weight")
        h = self._rmsnorm2d_inplace(h, f"{prefix}.norm.weight")
        return self._silu_inplace(h)

    def predict_chw(self, x_chw: np.ndarray) -> np.ndarray:
        """Run forward pass on a ``[3, H, W]`` float32 tensor -> ``[4, H_out, W_out]`` float32."""
        x = np.asarray(x_chw, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError(f"Expected [C, H, W] input, got shape {x.shape}")

        # Stem
        s0 = self._stem_conv3x3(x)
        s0 = self._rmsnorm2d_inplace(s0, "stem.1.weight")
        s0 = self._silu_inplace(s0)

        # Backbone stages
        c1, c2, c3 = self.stage_channels
        b1, b2, b3 = self.stage_blocks
        s1 = self._run_stage(s0, "stage1", self.stem_channels, c1, b1, dilate_last=False)
        s2 = self._run_stage(s1, "stage2", c1, c2, b2, dilate_last=False)
        s3 = self._run_stage(s2, "stage3", c2, c3, b3, dilate_last=True)

        # FPN
        p3 = self._conv1x1_cached(s3, "lat3.weight")
        lat2 = self._conv1x1_cached(s2, "lat2.weight")
        lat2 += self._bilinear_upsample_cached(p3, s2.shape[1], s2.shape[2])
        p2 = self._run_fpn_fuse(lat2, "fuse2")

        lat1 = self._conv1x1_cached(s1, "lat1.weight")
        lat1 += self._bilinear_upsample_cached(p2, s1.shape[1], s1.shape[2])
        p1 = self._run_fpn_fuse(lat1, "fuse1")

        if self.out_stride == 2:
            skip = self._conv1x1_cached(s0, "stem_skip.weight")
            skip += self._bilinear_upsample_cached(p1, s0.shape[1], s0.shape[2])
            feat = skip
        else:
            feat = p1

        # Head
        h = self._dw_conv3x3_cached(feat, "head_dw.weight", stride=1, dilation=1)
        h = self._rmsnorm2d_inplace(h, "head_norm.weight")
        h = self._silu_inplace(h)
        out = self._conv1x1_cached(h, "head_pw.weight", bias=self._head_bias)
        return out

    def predict(self, image_rgb_u8: np.ndarray) -> np.ndarray:
        """Predict 4-channel logits from an ``[H, W, 3]`` uint8 RGB image."""
        arr = np.asarray(image_rgb_u8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected [H, W, 3] RGB image, got shape {arr.shape}")
        h, w, _ = arr.shape
        x_chw = self._get_buf("input_chw", (3, h, w))
        np.copyto(x_chw, np.transpose(arr, (2, 0, 1)))
        x_chw /= np.float32(255.0)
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
