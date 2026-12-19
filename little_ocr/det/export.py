"""Compact binary export (.ldet) and zero-PyTorch loader for little-det."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .model import LittleDet

LDET_MAGIC = b"LDET"
LDET_VERSION = 1

BLOCK_T2 = 128
BLOCK_Q8 = 32
QMAX = 127.0


def _block_count(k: int, block: int) -> int:
    return (k + block - 1) // block


def pack_t2_matrix(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Quantize and pack a 2D weight matrix into exact little-infer t2 format."""
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {arr.shape}")
    out_features, in_features = arr.shape
    nb = _block_count(in_features, BLOCK_T2)
    kp = nb * BLOCK_T2
    pad = kp - in_features
    wp = np.pad(arr, ((0, 0), (0, pad)), mode="constant") if pad else arr

    blocks = wp.reshape(out_features, nb, BLOCK_T2)
    sums = np.abs(blocks).sum(axis=-1, dtype=np.float64)
    counts = np.full((nb,), float(BLOCK_T2), dtype=np.float64)
    counts[-1] = float(in_features - (nb - 1) * BLOCK_T2)
    abs_mean = (sums / counts).astype(np.float32)

    scales_f16 = abs_mean.astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    safe = np.where(scales_f32 == 0.0, 1.0, scales_f32)

    codes = np.clip(np.rint(blocks / safe[:, :, None]), -1.0, 1.0)
    codes = np.where(scales_f32[:, :, None] > 0.0, codes, 0.0).astype(np.int8)
    if pad:
        codes[:, -1, BLOCK_T2 - pad :] = 0

    c = (codes.reshape(out_features, nb, 4, 32) + 1).astype(np.uint8)
    packed = (
        c[:, :, 0, :]
        | (c[:, :, 1, :] << 2)
        | (c[:, :, 2, :] << 4)
        | (c[:, :, 3, :] << 6)
    )
    return np.ascontiguousarray(packed, dtype=np.uint8).tobytes(), np.ascontiguousarray(
        scales_f16, dtype="<f2"
    )


def unpack_t2_matrix(
    packed: bytes,
    scales: np.ndarray,
    out_features: int,
    in_features: int,
) -> np.ndarray:
    """Unpack little-infer t2 bytes + fp16 scales back to fp32 [out, in]."""
    nb = _block_count(in_features, BLOCK_T2)
    expected_bytes = out_features * nb * (BLOCK_T2 // 4)
    if len(packed) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} packed bytes, got {len(packed)}")

    raw = np.frombuffer(packed, dtype=np.uint8).reshape(out_features, nb, 32)
    c0 = (raw & 0x03).astype(np.int8) - 1
    c1 = ((raw >> 2) & 0x03).astype(np.int8) - 1
    c2 = ((raw >> 4) & 0x03).astype(np.int8) - 1
    c3 = ((raw >> 6) & 0x03).astype(np.int8) - 1
    codes = np.stack([c0, c1, c2, c3], axis=2).reshape(out_features, nb, BLOCK_T2)

    scales_f32 = np.asarray(scales, dtype=np.float32).reshape(out_features, nb, 1)
    deq = (codes.astype(np.float32) * scales_f32).reshape(out_features, nb * BLOCK_T2)
    return np.ascontiguousarray(deq[:, :in_features], dtype=np.float32)


def pack_q8_matrix(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D [out_f, in_f] (or 1x1 4D) matrix to int8 codes + fp16 scales.

    Uses ``block_size = 32`` when ``in_f % 32 == 0``, otherwise per-row
    (``block_size = in_f``).
    """
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[2] == 1 and arr.shape[3] == 1:
        arr = arr.reshape(arr.shape[0], arr.shape[1])
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")

    out_f, in_f = arr.shape
    block_size = BLOCK_Q8 if in_f % BLOCK_Q8 == 0 else in_f
    nb = in_f // block_size

    blocks = arr.reshape(out_f, nb, block_size)
    amax = np.abs(blocks).max(axis=-1)
    scales_f16 = (amax / QMAX).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    safe = np.where(scales_f32 > 0.0, scales_f32, 1.0)
    q = np.clip(np.rint(blocks / safe[:, :, None]), -QMAX, QMAX)
    q = np.where(scales_f32[:, :, None] > 0.0, q, 0.0).astype(np.int8)

    return (
        np.ascontiguousarray(q.reshape(out_f, in_f), dtype=np.int8),
        np.ascontiguousarray(scales_f16, dtype="<f2"),
    )


def unpack_q8_matrix(
    wq: np.ndarray,
    ws: np.ndarray,
    out_f: int,
    in_f: int,
) -> np.ndarray:
    """Reconstruct fp32 [out_f, in_f] matrix from q8 codes and fp16 scales."""
    block_size = BLOCK_Q8 if in_f % BLOCK_Q8 == 0 else in_f
    nb = in_f // block_size
    codes = np.asarray(wq, dtype=np.float32).reshape(out_f, nb, block_size)
    scales = np.asarray(ws, dtype=np.float32).reshape(out_f, nb, 1)
    return np.ascontiguousarray((codes * scales).reshape(out_f, in_f), dtype=np.float32)


def export_ldet(model: "LittleDet", path: str | Path) -> dict[str, Any]:
    """Export a LittleDet model to a self-contained ``.ldet`` binary file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    quant_weight_modes: dict[str, str] = {
        f"{name}.weight": mod.effective_quant_mode
        for name, mod in model.quant_convs()
    }

    payload_parts: list[bytes] = []
    tensor_dir: list[dict[str, Any]] = []
    offset = 0
    fp32_bytes = 0
    q8_bytes = 0
    t2_bytes = 0

    def add_fp32(name: str, arr: np.ndarray) -> None:
        nonlocal offset, fp32_bytes
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        tensor_dir.append(
            {
                "name": name,
                "format": "fp32",
                "shape": list(arr.shape),
                "offset": offset,
                "nbytes": len(raw),
            }
        )
        payload_parts.append(raw)
        offset += len(raw)
        fp32_bytes += len(raw)

    def add_q8(name: str, arr: np.ndarray) -> None:
        nonlocal offset, q8_bytes
        orig_shape = list(arr.shape)
        mat = arr.reshape(arr.shape[0], -1)
        out_f, in_f = mat.shape
        wq, ws = pack_q8_matrix(mat)
        codes_raw = np.ascontiguousarray(wq, dtype=np.int8).tobytes()
        scales_raw = np.ascontiguousarray(ws, dtype="<f2").tobytes()
        codes_offset = offset
        scales_offset = offset + len(codes_raw)
        tensor_dir.append(
            {
                "name": name,
                "format": "q8",
                "shape": orig_shape,
                "out_features": out_f,
                "in_features": in_f,
                "n_blocks": int(ws.shape[1]),
                "codes_offset": codes_offset,
                "codes_nbytes": len(codes_raw),
                "scales_offset": scales_offset,
                "scales_nbytes": len(scales_raw),
            }
        )
        payload_parts.append(codes_raw)
        payload_parts.append(scales_raw)
        offset += len(codes_raw) + len(scales_raw)
        q8_bytes += len(codes_raw) + len(scales_raw)

    def add_t2(name: str, arr: np.ndarray) -> None:
        nonlocal offset, t2_bytes
        orig_shape = list(arr.shape)
        mat = arr.reshape(arr.shape[0], -1)
        out_f, in_f = mat.shape
        packed, scales = pack_t2_matrix(mat)
        scales_raw = np.ascontiguousarray(scales, dtype="<f2").tobytes()
        packed_offset = offset
        scales_offset = offset + len(packed)
        tensor_dir.append(
            {
                "name": name,
                "format": "t2",
                "shape": orig_shape,
                "out_features": out_f,
                "in_features": in_f,
                "n_blocks": int(scales.shape[1]),
                "packed_offset": packed_offset,
                "packed_nbytes": len(packed),
                "scales_offset": scales_offset,
                "scales_nbytes": len(scales_raw),
            }
        )
        payload_parts.append(packed)
        payload_parts.append(scales_raw)
        offset += len(packed) + len(scales_raw)
        t2_bytes += len(packed) + len(scales_raw)

    for name, param in model.named_parameters():
        arr = param.detach().cpu().numpy().astype(np.float32, copy=False)
        fmt = quant_weight_modes.get(name, "fp32")
        if fmt == "t2":
            add_t2(name, arr)
        elif fmt == "q8":
            add_q8(name, arr)
        else:
            add_fp32(name, arr)

    header_obj = {
        "format": "ldet",
        "version": LDET_VERSION,
        "config": model.cfg.dict(),
        "tensors": tensor_dir,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )

    with out_path.open("wb") as f:
        f.write(LDET_MAGIC)
        f.write(struct.pack("<II", LDET_VERSION, len(header_bytes)))
        f.write(header_bytes)
        for part in payload_parts:
            f.write(part)

    file_bytes = out_path.stat().st_size
    return {
        "path": str(out_path),
        "file_bytes": file_bytes,
        "header_bytes": len(header_bytes),
        "fp32_bytes": fp32_bytes,
        "q8_bytes": q8_bytes,
        "t2_bytes": t2_bytes,
        "n_tensors": len(tensor_dir),
    }


def load_ldet(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load a ``.ldet`` binary file with zero PyTorch dependency."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != LDET_MAGIC:
        raise ValueError(f"Invalid .ldet file magic in {path}")
    version, header_len = struct.unpack("<II", raw[4:12])
    if version != LDET_VERSION:
        raise ValueError(f"Unsupported .ldet version {version}")

    header_end = 12 + header_len
    header = json.loads(raw[12:header_end].decode("utf-8"))
    payload = memoryview(raw)[header_end:]

    tensors: dict[str, np.ndarray] = {}
    for entry in header["tensors"]:
        name = entry["name"]
        fmt = entry["format"]
        shape = tuple(entry["shape"])
        if fmt == "fp32":
            off = entry["offset"]
            nb = entry["nbytes"]
            arr = np.frombuffer(payload[off : off + nb], dtype="<f4").reshape(shape).copy()
            tensors[name] = arr
        elif fmt == "q8":
            c_off = entry["codes_offset"]
            c_nb = entry["codes_nbytes"]
            s_off = entry["scales_offset"]
            s_nb = entry["scales_nbytes"]
            out_f = entry["out_features"]
            in_f = entry["in_features"]
            n_blocks = entry["n_blocks"]
            wq = np.frombuffer(payload[c_off : c_off + c_nb], dtype=np.int8).reshape(out_f, in_f)
            ws = np.frombuffer(payload[s_off : s_off + s_nb], dtype="<f2").reshape(
                out_f, n_blocks
            )
            tensors[name] = unpack_q8_matrix(wq, ws, out_f, in_f).reshape(shape)
        elif fmt == "t2":
            p_off = entry["packed_offset"]
            p_nb = entry["packed_nbytes"]
            s_off = entry["scales_offset"]
            s_nb = entry["scales_nbytes"]
            out_f = entry["out_features"]
            in_f = entry["in_features"]
            n_blocks = entry["n_blocks"]
            packed = bytes(payload[p_off : p_off + p_nb])
            scales = np.frombuffer(payload[s_off : s_off + s_nb], dtype="<f2").reshape(
                out_f, n_blocks
            )
            tensors[name] = unpack_t2_matrix(packed, scales, out_f, in_f).reshape(shape)
        else:
            raise ValueError(f"Unknown tensor format {fmt!r} for {name}")

    return header, tensors
