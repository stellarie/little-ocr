"""Compact binary export (.locr / .q8pack) and little-infer parity verification."""
from __future__ import annotations

import argparse
import ctypes
import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

if TYPE_CHECKING:
    import torch

    from .model import RecogniserV2
    from .taxonomy import VocabPack

LOCR_MAGIC = b"LOCR"
LOCR_VERSION = 1
Q8PK_MAGIC = b"Q8PK"
Q8PK_VERSION = 1

BLOCK_T2 = 128
BLOCK_Q8 = 32
QMAX = 127.0


def _block_count(k: int, block: int) -> int:
    return (k + block - 1) // block


def pack_t2_matrix(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Quantize and pack a 2D weight matrix into exact little-infer t2 format.

    Layout matches ``little_t2_quantize`` / ``little_t2_pack``:
    - Per output row, 128-element blocks with fp16-rounded ``mean(|w|)`` scale.
    - Codes in ``{-1, 0, 1}`` mapped to ``{0, 1, 2}`` (``code = weight + 1``).
    - In each 128-element block (32 bytes), byte ``j`` holds values
      ``j, j+32, j+64, j+96`` at bit offsets ``0, 2, 4, 6``.
    - Columns past ``in_features`` up to ``kp128`` are padded with weight 0 (code 1).
    """
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {arr.shape}")
    out_features, in_features = arr.shape
    nb = _block_count(in_features, BLOCK_T2)
    kp = nb * BLOCK_T2
    pad = kp - in_features
    wp = np.pad(arr, ((0, 0), (0, pad)), mode="constant") if pad else arr

    # float64 accumulation matches CPU _block_abs_mean and little_t2_quantize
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

    # Pack 4 trits/byte: byte j holds (j, j+32, j+64, j+96) at bits (0, 2, 4, 6)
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
    """Unpack little-infer t2 bytes + fp16 scales back to fp32 ``[out, in]``."""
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


def _quantize_q8_numpy(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [N, D] fp32 rows into int8 [N, D] + fp16 [N, D // 32]."""
    arr = np.asarray(weight, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D prototype weight, got shape {arr.shape}")
    n, d = arr.shape
    if d % BLOCK_Q8 != 0:
        raise ValueError(f"Prototype dim {d} must be divisible by BLOCK_Q8={BLOCK_Q8}")
    nb = d // BLOCK_Q8
    blocks = arr.reshape(n, nb, BLOCK_Q8)
    amax = np.abs(blocks).max(axis=-1)
    scales_f16 = (amax / QMAX).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    safe = np.where(scales_f32 > 0.0, scales_f32, 1.0)
    q = np.clip(np.rint(blocks / safe[:, :, None]), -QMAX, QMAX)
    q = np.where(scales_f32[:, :, None] > 0.0, q, 0.0).astype(np.int8)
    return np.ascontiguousarray(q.reshape(n, d), dtype=np.int8), np.ascontiguousarray(
        scales_f16, dtype="<f2"
    )


def _dequantize_q8_numpy(wq: np.ndarray, ws: np.ndarray) -> np.ndarray:
    n, d = wq.shape
    nb = ws.shape[1]
    return (
        wq.astype(np.float32).reshape(n, nb, BLOCK_Q8)
        * ws.astype(np.float32).reshape(n, nb, 1)
    ).reshape(n, d)


def export_locr(model: "RecogniserV2", path: str | Path) -> dict[str, Any]:
    """Export a RecogniserV2 backbone to a self-contained ``.locr`` binary file."""
    import torch.nn as nn

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload_parts: list[bytes] = []
    tensor_dir: list[dict[str, Any]] = []
    offset = 0
    fp32_bytes = 0
    t2_bytes = 0
    q8_bytes = 0

    def add_fp32(name: str, tensor: "torch.Tensor") -> None:
        nonlocal offset, fp32_bytes
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4")
        raw = arr.tobytes()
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

    def add_t2(name: str, tensor: "torch.Tensor") -> None:
        nonlocal offset, t2_bytes
        arr = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
        out_f, in_f = arr.shape
        packed, scales = pack_t2_matrix(arr)
        scales_raw = np.ascontiguousarray(scales, dtype="<f2").tobytes()
        packed_offset = offset
        scales_offset = offset + len(packed)
        tensor_dir.append(
            {
                "name": name,
                "format": "t2",
                "shape": [out_f, in_f],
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

    def add_q8(name: str, tensor: "torch.Tensor") -> None:
        nonlocal offset, q8_bytes
        arr = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
        out_f, in_f = arr.shape
        wq, ws = _quantize_q8_numpy(arr)
        packed = np.ascontiguousarray(wq, dtype=np.int8).tobytes()
        scales_raw = np.ascontiguousarray(ws, dtype="<f2").tobytes()
        packed_offset = offset
        scales_offset = offset + len(packed)
        tensor_dir.append(
            {
                "name": name,
                "format": "q8",
                "shape": [out_f, in_f],
                "out_features": out_f,
                "in_features": in_f,
                "n_blocks": int(ws.shape[1]),
                "packed_offset": packed_offset,
                "packed_nbytes": len(packed),
                "scales_offset": scales_offset,
                "scales_nbytes": len(scales_raw),
            }
        )
        payload_parts.append(packed)
        payload_parts.append(scales_raw)
        offset += len(packed) + len(scales_raw)
        q8_bytes += len(packed) + len(scales_raw)

    add_fp32("patch_embed.weight", model.patch_embed.weight)
    add_fp32("cls", model.cls)
    add_fp32("pos", model.pos)
    add_fp32("norm.weight", model.norm.weight)
    if isinstance(model.embed_proj, nn.Linear):
        add_fp32("embed_proj.weight", model.embed_proj.weight)

    for i, blk in enumerate(model.blocks):
        add_fp32(f"blocks.{i}.n1.weight", blk.n1.weight)
        add_fp32(f"blocks.{i}.n2.weight", blk.n2.weight)

    quant_mode = getattr(model.cfg, "quant_mode", "t2")
    for name, mod in model.quant_linears():
        if quant_mode == "q8":
            add_q8(f"{name}.weight", mod.weight)
        else:
            add_t2(f"{name}.weight", mod.weight)

    header_obj = {
        "format": "locr",
        "version": LOCR_VERSION,
        "config": model.cfg.dict(),
        "tensors": tensor_dir,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    with out_path.open("wb") as f:
        f.write(LOCR_MAGIC)
        f.write(struct.pack("<II", LOCR_VERSION, len(header_bytes)))
        f.write(header_bytes)
        for part in payload_parts:
            f.write(part)

    file_bytes = out_path.stat().st_size
    return {
        "path": str(out_path),
        "file_bytes": file_bytes,
        "header_bytes": len(header_bytes),
        "fp32_bytes": fp32_bytes,
        "t2_bytes": t2_bytes,
        "q8_bytes": q8_bytes,
        "n_tensors": len(tensor_dir),
    }


def load_locr(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load a ``.locr`` binary file with zero PyTorch dependency."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != LOCR_MAGIC:
        raise ValueError(f"Invalid .locr file magic in {path}")
    version, header_len = struct.unpack("<II", raw[4:12])
    if version != LOCR_VERSION:
        raise ValueError(f"Unsupported .locr version {version}")
    header_end = 12 + header_len
    header = json.loads(raw[12:header_end].decode("utf-8"))
    payload = memoryview(raw)[header_end:]

    tensors: dict[str, np.ndarray] = {}
    for entry in header["tensors"]:
        name = entry["name"]
        fmt = entry["format"]
        if fmt == "fp32":
            off = entry["offset"]
            nb = entry["nbytes"]
            arr = np.frombuffer(payload[off : off + nb], dtype="<f4").reshape(entry["shape"])
            tensors[name] = arr.astype(np.float32, copy=True)
        elif fmt == "t2":
            p_off = entry["packed_offset"]
            p_nb = entry["packed_nbytes"]
            s_off = entry["scales_offset"]
            s_nb = entry["scales_nbytes"]
            out_f = int(entry["out_features"])
            in_f = int(entry["in_features"])
            n_blocks = int(entry["n_blocks"])
            packed_bytes = bytes(payload[p_off : p_off + p_nb])
            scales = np.frombuffer(payload[s_off : s_off + s_nb], dtype="<f2").reshape(
                out_f, n_blocks
            ).copy()
            tensors[name] = unpack_t2_matrix(packed_bytes, scales, out_f, in_f)
            tensors[f"{name}.packed"] = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(
                out_f, n_blocks * (BLOCK_T2 // 4)
            ).copy()
            tensors[f"{name}.scales"] = scales
        elif fmt == "q8":
            p_off = entry["packed_offset"]
            p_nb = entry["packed_nbytes"]
            s_off = entry["scales_offset"]
            s_nb = entry["scales_nbytes"]
            out_f = int(entry["out_features"])
            in_f = int(entry["in_features"])
            n_blocks = int(entry["n_blocks"])
            wq = np.frombuffer(payload[p_off : p_off + p_nb], dtype=np.int8).reshape(
                out_f, in_f
            ).copy()
            ws = np.frombuffer(payload[s_off : s_off + s_nb], dtype="<f2").reshape(
                out_f, n_blocks
            ).copy()
            tensors[name] = _dequantize_q8_numpy(wq, ws)
            tensors[f"{name}.packed"] = wq
            tensors[f"{name}.scales"] = ws
        else:
            raise ValueError(f"Unknown tensor format {fmt!r} for {name}")

    return header, tensors


def export_q8pack(
    head_weight: "torch.Tensor | np.ndarray",
    pack: "VocabPack",
    path: str | Path,
    cos_scale: float = 24.0,
) -> dict[str, Any]:
    """Export L2-normalized CosFace prototypes to a modular ``.q8pack`` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(head_weight, "detach"):
        w = head_weight.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        w = np.asarray(head_weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D head_weight, got shape {w.shape}")
    n_proto, embed_dim = w.shape
    if len(pack.entries) != n_proto:
        raise ValueError(
            f"VocabPack entry count ({len(pack.entries)}) != head_weight rows ({n_proto})"
        )

    norms = np.linalg.norm(w, axis=-1, keepdims=True)
    w_norm = w / np.maximum(norms, 1e-12)
    wq, ws = _quantize_q8_numpy(w_norm)

    wq_raw = np.ascontiguousarray(wq, dtype=np.int8).tobytes()
    ws_raw = np.ascontiguousarray(ws, dtype="<f2").tobytes()
    bytes_per_proto = embed_dim + (embed_dim // BLOCK_Q8) * 2

    header_obj = {
        "format": "q8pack",
        "version": Q8PK_VERSION,
        "pack_name": pack.name,
        "embed_dim": int(embed_dim),
        "n_prototypes": int(n_proto),
        "cos_scale": float(cos_scale),
        "block_size": BLOCK_Q8,
        "bytes_per_prototype": int(bytes_per_proto),
        "entries": [
            {
                "prototype_id": e.prototype_id,
                "character_id": e.character_id,
                "char": e.char,
                "script_id": e.script_id,
            }
            for e in pack.entries
        ],
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    with out_path.open("wb") as f:
        f.write(Q8PK_MAGIC)
        f.write(struct.pack("<II", Q8PK_VERSION, len(header_bytes)))
        f.write(header_bytes)
        f.write(wq_raw)
        f.write(ws_raw)

    return {
        "path": str(out_path),
        "file_bytes": out_path.stat().st_size,
        "header_bytes": len(header_bytes),
        "payload_bytes": len(wq_raw) + len(ws_raw),
        "bytes_per_prototype": bytes_per_proto,
        "n_prototypes": int(n_proto),
        "embed_dim": int(embed_dim),
    }


def load_q8pack(path: str | Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Load a ``.q8pack`` binary file with zero PyTorch dependency."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != Q8PK_MAGIC:
        raise ValueError(f"Invalid .q8pack file magic in {path}")
    version, header_len = struct.unpack("<II", raw[4:12])
    if version != Q8PK_VERSION:
        raise ValueError(f"Unsupported .q8pack version {version}")
    header_end = 12 + header_len
    header = json.loads(raw[12:header_end].decode("utf-8"))
    payload = memoryview(raw)[header_end:]

    n_proto = int(header["n_prototypes"])
    embed_dim = int(header["embed_dim"])
    n_blocks = embed_dim // BLOCK_Q8
    wq_nbytes = n_proto * embed_dim
    ws_nbytes = n_proto * n_blocks * 2

    if len(payload) != wq_nbytes + ws_nbytes:
        raise ValueError(
            f"Expected {wq_nbytes + ws_nbytes} payload bytes, got {len(payload)}"
        )

    wq = np.frombuffer(payload[:wq_nbytes], dtype=np.int8).reshape(n_proto, embed_dim).copy()
    ws = np.frombuffer(payload[wq_nbytes:], dtype="<f2").reshape(n_proto, n_blocks).copy()
    return header, wq, ws


def _find_little_gemm_dll() -> Path | None:
    """Locate a compiled little_gemm shared library if present."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "little-infer" / "gemm" / "build" / "little_gemm.dll",
        here.parents[3] / "little-infer" / "gemm" / "build" / "Release" / "little_gemm.dll",
        here.parents[3] / "little-infer" / "gemm" / "little_gemm.dll",
        here.parents[3] / "little-infer" / "gemm" / "build" / "liblittle_gemm.so",
        here.parents[3] / "little-infer" / "gemm" / "liblittle_gemm.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _np_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(var + eps)) * weight


def _np_act_int8(x: np.ndarray) -> np.ndarray:
    amax = np.max(np.abs(x), axis=-1, keepdims=True).astype(np.float32, copy=False)
    safe = np.where(amax > np.float32(0.0), amax, np.float32(1.0))
    qmax = np.float32(QMAX)
    codes = np.clip(np.rint(x * (qmax / safe)), -qmax, qmax)
    return (codes * (amax / qmax)).astype(np.float32, copy=False)


def _np_linear(x: np.ndarray, w: np.ndarray, ternary: bool) -> np.ndarray:
    inp = _np_act_int8(x) if ternary else x
    return inp @ w.T


def _np_silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _np_patchify(x: np.ndarray, patch_size: int, stride: int, padding: int) -> np.ndarray:
    b, c, h, w = x.shape
    if padding > 0:
        x = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant")
    gh = (h + 2 * padding - patch_size) // stride + 1
    gw = (w + 2 * padding - patch_size) // stride + 1
    patches = []
    for row in range(gh):
        for col in range(gw):
            r0 = row * stride
            c0 = col * stride
            patch = x[:, :, r0 : r0 + patch_size, c0 : c0 + patch_size]
            patches.append(patch.reshape(b, c * patch_size * patch_size))
    return np.stack(patches, axis=1).astype(np.float32)


def _np_encode(header: dict[str, Any], tensors: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    cfg = header["config"]
    hidden = int(cfg["hidden"])
    n_heads = int(cfg["n_heads"])
    head_dim = hidden // n_heads
    n_layers = int(cfg["n_layers"])
    ffn = int(cfg["ffn"])
    eps = float(cfg["eps"])
    ternary = bool(cfg["ternary"])
    final_cls_only = bool(cfg["final_cls_only"])

    patches = _np_patchify(x, int(cfg["patch_size"]), int(cfg["stride"]), int(cfg["padding"]))
    t = patches @ tensors["patch_embed.weight"].T
    cls_tok = np.broadcast_to(tensors["cls"], (x.shape[0], 1, hidden)).copy()
    t = np.concatenate([cls_tok, t], axis=1) + tensors["pos"]

    scale = 1.0 / np.sqrt(float(head_dim))
    for i in range(n_layers):
        cls_only = final_cls_only and (i == n_layers - 1)
        xn = _np_rmsnorm(t, tensors[f"blocks.{i}.n1.weight"], eps)
        qkv_w = tensors[f"blocks.{i}.attn.qkv.weight"]
        out_w = tensors[f"blocks.{i}.attn.out.weight"]
        b, seq, _ = xn.shape

        if cls_only:
            q = _np_linear(xn[:, :1], qkv_w[:hidden], ternary)
            kv = _np_linear(xn, qkv_w[hidden:], ternary)
            k, v = kv[..., :hidden], kv[..., hidden:]
            q = q.reshape(b, 1, n_heads, head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(b, seq, n_heads, head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(b, seq, n_heads, head_dim).transpose(0, 2, 1, 3)
            attn = _np_softmax((q @ k.transpose(0, 1, 3, 2)) * scale, axis=-1) @ v
            attn_out = _np_linear(attn.transpose(0, 2, 1, 3).reshape(b, 1, hidden), out_w, ternary)
            t_cls = t[:, :1] + attn_out
            xn2 = _np_rmsnorm(t_cls, tensors[f"blocks.{i}.n2.weight"], eps)
            gu = _np_linear(xn2, tensors[f"blocks.{i}.mlp.gate_up.weight"], ternary)
            gate, up = gu[..., :ffn], gu[..., ffn:]
            mlp_out = _np_linear(_np_silu(gate) * up, tensors[f"blocks.{i}.mlp.down.weight"], ternary)
            t = t_cls + mlp_out
        else:
            qkv = _np_linear(xn, qkv_w, ternary)
            q, k, v = qkv[..., :hidden], qkv[..., hidden : 2 * hidden], qkv[..., 2 * hidden :]
            q = q.reshape(b, seq, n_heads, head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(b, seq, n_heads, head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(b, seq, n_heads, head_dim).transpose(0, 2, 1, 3)
            attn = _np_softmax((q @ k.transpose(0, 1, 3, 2)) * scale, axis=-1) @ v
            attn_out = _np_linear(attn.transpose(0, 2, 1, 3).reshape(b, seq, hidden), out_w, ternary)
            t = t + attn_out
            xn2 = _np_rmsnorm(t, tensors[f"blocks.{i}.n2.weight"], eps)
            gu = _np_linear(xn2, tensors[f"blocks.{i}.mlp.gate_up.weight"], ternary)
            gate, up = gu[..., :ffn], gu[..., ffn:]
            mlp_out = _np_linear(_np_silu(gate) * up, tensors[f"blocks.{i}.mlp.down.weight"], ternary)
            t = t + mlp_out

    cls_out = _np_rmsnorm(t[:, 0], tensors["norm.weight"], eps)
    if "embed_proj.weight" in tensors:
        cls_out = cls_out @ tensors["embed_proj.weight"].T
    norms = np.linalg.norm(cls_out, axis=-1, keepdims=True)
    return (cls_out / np.maximum(norms, 1e-12)).astype(np.float32)


def verify_little_infer_parity(
    model: "RecogniserV2",
    locr_path: str | Path,
    q8pack_path: str | Path,
) -> dict[str, Any]:
    """Verify exported .locr and .q8pack against PyTorch RecogniserV2 (and little_gemm.dll if found)."""
    import torch
    import torch.nn.functional as F

    from .quant import q8_prototype_logits, q8_weight_ste, ternary_weight_ste

    locr_p = Path(locr_path)
    q8_p = Path(q8pack_path)
    header, tensors = load_locr(locr_p)
    q8_header, wq, ws = load_q8pack(q8_p)

    # 1. Exact t2/q8 weight parity
    quant_mode = getattr(model.cfg, "quant_mode", "t2")
    weight_ste = q8_weight_ste if quant_mode == "q8" else ternary_weight_ste
    max_t2_weight_diff = 0.0
    for name, mod in model.quant_linears():
        ref_w = weight_ste(mod.weight.detach()).cpu().numpy()
        got_w = tensors[f"{name}.weight"]
        diff = float(np.max(np.abs(ref_w - got_w)))
        max_t2_weight_diff = max(max_t2_weight_diff, diff)

    # 2. Prototype q8 cosine parity
    with torch.no_grad():
        w_norm_ref = F.normalize(model.head.weight.detach().float(), dim=-1).cpu().numpy()
    w_q8_deq = _dequantize_q8_numpy(wq, ws)
    w_q8_norm = w_q8_deq / np.maximum(np.linalg.norm(w_q8_deq, axis=-1, keepdims=True), 1e-12)
    q8_min_cos = float(np.min(np.sum(w_norm_ref * w_q8_norm, axis=-1)))

    # 3. End-to-end forward parity (NumPy unpacked t2/q8 vs PyTorch RecogniserV2)
    rng = np.random.default_rng(0)
    img_size = int(model.cfg.img_size)
    x_np = rng.standard_normal((2, 1, img_size, img_size)).astype(np.float32)
    x_pt = torch.from_numpy(x_np)

    model_was_training = model.training
    model.eval()
    with torch.no_grad():
        emb_pt = model.encode(x_pt)
        logits_pt_q8 = q8_prototype_logits(
            emb_pt,
            torch.from_numpy(wq),
            torch.from_numpy(ws),
            scale=float(q8_header["cos_scale"]),
        )
    if model_was_training:
        model.train()

    emb_np = _np_encode(header, tensors, x_np)
    logits_np = (emb_np @ w_q8_deq.T) * float(q8_header["cos_scale"])

    max_emb_diff = float(np.max(np.abs(emb_pt.cpu().numpy() - emb_np)))
    max_logit_diff = float(np.max(np.abs(logits_pt_q8.cpu().numpy() - logits_np)))

    # 4. Optional ctypes parity against compiled little_gemm.dll
    dll_path = _find_little_gemm_dll()
    gemm_t2_max_diff: float | None = None
    gemm_q8_max_diff: float | None = None
    if dll_path is not None:
        lib = ctypes.CDLL(str(dll_path))
        # little_t2_gemm(x, m, wp, ws, n, k, y, threads)
        lib.little_t2_gemm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.little_t2_gemm.restype = ctypes.c_int

        if quant_mode == "t2":
            first_name, first_mod = next(model.quant_linears())
            n_out, k_in = first_mod.weight.shape
            x_test = np.ascontiguousarray(rng.standard_normal((4, k_in)).astype(np.float32))
            wp = np.ascontiguousarray(tensors[f"{first_name}.weight.packed"], dtype=np.uint8)
            ws_t2 = np.ascontiguousarray(tensors[f"{first_name}.weight.scales"].view(np.uint16))
            y_c = np.zeros((4, n_out), dtype=np.float32)
            rc = lib.little_t2_gemm(
                x_test.ctypes.data, 4, wp.ctypes.data, ws_t2.ctypes.data, n_out, k_in, y_c.ctypes.data, 1
            )
            if rc == 0:
                y_ref = _np_linear(x_test, tensors[f"{first_name}.weight"], ternary=True)
                gemm_t2_max_diff = float(np.max(np.abs(y_c - y_ref)))

        # little_q8_gemv(x, wq, ws, n, k, y, threads)
        lib.little_q8_gemv.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.little_q8_gemv.restype = ctypes.c_int
        x_vec = np.ascontiguousarray(emb_np[0], dtype=np.float32)
        ws_q8_u16 = np.ascontiguousarray(ws.view(np.uint16))
        y_q8 = np.zeros((wq.shape[0],), dtype=np.float32)
        rc_q8 = lib.little_q8_gemv(
            x_vec.ctypes.data,
            wq.ctypes.data,
            ws_q8_u16.ctypes.data,
            wq.shape[0],
            wq.shape[1],
            y_q8.ctypes.data,
            1,
        )
        if rc_q8 == 0:
            y_q8_ref = x_vec @ w_q8_deq.T
            gemm_q8_max_diff = float(np.max(np.abs(y_q8 - y_q8_ref)))

    passed = (
        max_t2_weight_diff < 1e-5
        and q8_min_cos > 0.999
        and max_emb_diff < 1e-4
        and max_logit_diff < 1e-3
    )

    return {
        "locr_bytes": locr_p.stat().st_size,
        "q8pack_bytes": q8_p.stat().st_size,
        "max_t2_weight_diff": max_t2_weight_diff,
        "q8_prototype_min_cosine": q8_min_cos,
        "max_embedding_diff": max_emb_diff,
        "max_logit_diff": max_logit_diff,
        "gemm_dll_found": dll_path is not None,
        "gemm_dll_path": str(dll_path) if dll_path is not None else None,
        "gemm_t2_max_diff": gemm_t2_max_diff,
        "gemm_q8_max_diff": gemm_q8_max_diff,
        "passed": passed,
    }


def export_modular_q8packs(
    head_weight: "torch.Tensor | np.ndarray",
    trained_chars: Sequence[str],
    out_dir: str | Path,
    cos_scale: float = 24.0,
    pack_names: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Slice ``head_weight`` into modular ``.q8pack`` files under ``out_dir``."""
    from .taxonomy import (
        MODULAR_PACK_NAMES,
        PrototypeEntry,
        VocabPack,
        build_modular_pack_charsets,
        infer_script_id,
    )

    selected = tuple(MODULAR_PACK_NAMES) if pack_names is None else tuple(pack_names)
    if not selected:
        raise ValueError("pack_names must not be empty")
    unknown = [name for name in selected if name not in MODULAR_PACK_NAMES]
    if unknown:
        raise ValueError(
            f"Unknown modular pack name(s): {unknown}; expected subset of {MODULAR_PACK_NAMES}"
        )

    if hasattr(head_weight, "detach"):
        w_cpu = head_weight.detach().cpu()
    else:
        w_cpu = np.asarray(head_weight, dtype=np.float32)

    if w_cpu.ndim != 2:
        raise ValueError(f"Expected 2D head_weight, got shape {tuple(w_cpu.shape)}")

    chars_list = [str(ch) for ch in trained_chars]
    if len(chars_list) != int(w_cpu.shape[0]):
        raise ValueError(
            f"trained_chars length ({len(chars_list)}) != head_weight rows ({int(w_cpu.shape[0])})"
        )

    char_to_idx: dict[str, int] = {}
    for idx, ch in enumerate(chars_list):
        char_to_idx.setdefault(ch, idx)

    charsets = build_modular_pack_charsets(chars_list)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fixed_scripts = {
        "jp_core": "modern_ja",
        "jp_extended": "modern_ja",
        "zh_sc": "modern_zh_sc",
        "zh_tc": "modern_zh_tc",
    }

    summary: dict[str, dict[str, Any]] = {}
    for pack_name in selected:
        pack_chars = charsets[pack_name]
        if not pack_chars:
            raise ValueError(
                f"Modular pack {pack_name!r} has 0 entries for the provided trained_chars"
            )
        indices = [char_to_idx[ch] for ch in pack_chars]
        fixed_script = fixed_scripts.get(pack_name)
        entries = [
            PrototypeEntry(
                prototype_id=local_i,
                character_id=ord(ch),
                char=ch,
                script_id=fixed_script if fixed_script is not None else infer_script_id(ch),
                pack_name=pack_name,
            )
            for local_i, ch in enumerate(pack_chars)
        ]
        pack = VocabPack(name=pack_name, entries=entries)
        meta = export_q8pack(
            w_cpu[indices],
            pack,
            out_path / f"{pack_name}.q8pack",
            cos_scale=cos_scale,
        )
        summary[pack_name] = meta
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint to slice a trained checkpoint + pan_cjk pack into modular .q8pack files."""
    from .taxonomy import MODULAR_PACK_NAMES

    parser = argparse.ArgumentParser(
        description="Export modular .q8pack files from a trained RecogniserV2 checkpoint."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run directory containing t2.pt (or fp32.pt) and pan_cjk.q8pack.",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="Explicit checkpoint path (t2.pt or fp32.pt).",
    )
    parser.add_argument(
        "--base-pack",
        type=Path,
        default=None,
        help="Explicit base pan_cjk.q8pack path providing ordered trained_chars.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for modular .q8pack files (defaults to <run-dir>/packs).",
    )
    parser.add_argument(
        "--packs",
        nargs="+",
        default=list(MODULAR_PACK_NAMES),
        choices=list(MODULAR_PACK_NAMES),
        help="Modular pack names to export.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.run_dir is None and (args.ckpt is None or args.base_pack is None):
        parser.error("Provide --run-dir or both --ckpt and --base-pack")

    if args.ckpt is not None:
        ckpt_path = args.ckpt
    else:
        t2_candidate = args.run_dir / "t2.pt"
        fp32_candidate = args.run_dir / "fp32.pt"
        ckpt_path = t2_candidate if t2_candidate.is_file() else fp32_candidate

    base_pack_path = args.base_pack if args.base_pack is not None else (args.run_dir / "pan_cjk.q8pack")
    out_dir = args.out_dir if args.out_dir is not None else (
        args.run_dir / "packs" if args.run_dir is not None else ckpt_path.parent / "packs"
    )

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not base_pack_path.is_file():
        raise FileNotFoundError(f"Base pack not found: {base_pack_path}")

    import torch

    q8_header, _, _ = load_q8pack(base_pack_path)
    trained_chars = [str(entry["char"]) for entry in q8_header["entries"]]
    cos_scale = float(q8_header.get("cos_scale", 24.0))

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "head.weight" in ckpt:
        head_weight = ckpt["head.weight"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt and "head.weight" in ckpt["state_dict"]:
        head_weight = ckpt["state_dict"]["head.weight"]
    else:
        raise KeyError(f"Could not find 'head.weight' in checkpoint {ckpt_path}")

    summary = export_modular_q8packs(
        head_weight=head_weight,
        trained_chars=trained_chars,
        out_dir=out_dir,
        cos_scale=cos_scale,
        pack_names=args.packs,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
