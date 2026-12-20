"""Zero-PyTorch standalone inference engine for little-ocr v2 (.locr + .q8pack).

Designed for low-RSS, low-latency single-glyph inference (e.g. chibipop hover OCR):
- Zero PyTorch dependency (stdlib + NumPy + optional ctypes FFI to little_gemm.dll).
- Backbone linear weights stay packed in 2-bit ternary (t2) format.
- Prototype tables stay packed in 8-bit block-quantized (q8) format (136 B/proto).
- Pre-allocated reusable scratch buffers for single-glyph forward passes.
- Final-block CLS-only execution (K/V for all tokens, Q/attn-out/SwiGLU for CLS only).
- Bounded LRU crop cache for instant repeat hover-crop hits.
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from .export import (
    BLOCK_Q8,
    BLOCK_T2,
    QMAX,
    _find_little_gemm_dll,
    load_locr,
    load_q8pack,
    unpack_t2_matrix,
)


def _rmsnorm_into(x: np.ndarray, weight: np.ndarray, eps: float, out: np.ndarray) -> np.ndarray:
    """Compute RMSNorm(x, weight, eps) into ``out``."""
    np.multiply(x, x, out=out)
    var = np.mean(out, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(var + eps)
    np.multiply(x, inv_rms, out=out)
    np.multiply(out, weight, out=out)
    return out


def _act_int8(x: np.ndarray) -> np.ndarray:
    """Per-token symmetric int8 activation fake-quantization matching little_t2_gemm."""
    amax = np.max(np.abs(x), axis=-1, keepdims=True).astype(np.float32, copy=False)
    safe = np.where(amax > np.float32(0.0), amax, np.float32(1.0))
    qmax = np.float32(QMAX)
    codes = np.clip(np.rint(x * (qmax / safe)), -qmax, qmax)
    return (codes * (amax / qmax)).astype(np.float32, copy=False)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class _LittleGemmBackend:
    """Thin ctypes wrapper around little_gemm.dll / liblittle_gemm.so."""

    def __init__(self, dll_path: Path) -> None:
        self.dll_path = dll_path
        lib = ctypes.CDLL(str(dll_path))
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
        self.has_q8_gemm = hasattr(lib, "little_q8_gemm")
        if self.has_q8_gemm:
            lib.little_q8_gemm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            lib.little_q8_gemm.restype = ctypes.c_int
        self._lib = lib

    def t2_gemm(
        self,
        x: np.ndarray,
        wp: np.ndarray,
        ws_u16: np.ndarray,
        n_out: int,
        k_in: int,
        out: np.ndarray,
        threads: int = 1,
    ) -> None:
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        m = int(x_c.shape[0])
        rc = self._lib.little_t2_gemm(
            x_c.ctypes.data,
            m,
            wp.ctypes.data,
            ws_u16.ctypes.data,
            n_out,
            k_in,
            out.ctypes.data,
            threads,
        )
        if rc != 0:
            raise RuntimeError(f"little_t2_gemm failed with rc={rc}")

    def q8_gemv(
        self,
        x_vec: np.ndarray,
        wq: np.ndarray,
        ws_u16: np.ndarray,
        out: np.ndarray,
        threads: int = 1,
    ) -> None:
        x_c = np.ascontiguousarray(x_vec, dtype=np.float32)
        n_proto, d = wq.shape
        rc = self._lib.little_q8_gemv(
            x_c.ctypes.data,
            wq.ctypes.data,
            ws_u16.ctypes.data,
            n_proto,
            d,
            out.ctypes.data,
            threads,
        )
        if rc != 0:
            raise RuntimeError(f"little_q8_gemv failed with rc={rc}")

    def q8_gemm(
        self,
        x: np.ndarray,
        wq: np.ndarray,
        ws_u16: np.ndarray,
        n_out: int,
        k_in: int,
        out: np.ndarray,
        threads: int = 1,
    ) -> None:
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        m = int(x_c.shape[0])
        rc = self._lib.little_q8_gemm(
            x_c.ctypes.data,
            m,
            wq.ctypes.data,
            ws_u16.ctypes.data,
            n_out,
            k_in,
            out.ctypes.data,
            threads,
        )
        if rc != 0:
            raise RuntimeError(f"little_q8_gemm failed with rc={rc}")


class StandaloneRecogniser:
    """Zero-PyTorch standalone inference engine for little-ocr v2."""

    def __init__(
        self,
        locr_path: str | Path,
        q8pack_paths: str | Path | Sequence[str | Path],
        cache_size: int = 256,
        use_little_gemm: bool = True,
        q8_chunk_size: int = 1024,
    ) -> None:
        self.locr_path = Path(locr_path)
        if isinstance(q8pack_paths, (str, Path)):
            self.q8pack_paths = [Path(q8pack_paths)]
        else:
            self.q8pack_paths = [Path(p) for p in q8pack_paths]
        if not self.q8pack_paths:
            raise ValueError("At least one .q8pack path must be provided")

        self.cache_size = max(0, int(cache_size))
        self.q8_chunk_size = max(1, int(q8_chunk_size))

        # Optional little_gemm.dll backend
        self._gemm: _LittleGemmBackend | None = None
        if use_little_gemm:
            dll_path = _find_little_gemm_dll()
            if dll_path is not None:
                try:
                    self._gemm = _LittleGemmBackend(dll_path)
                except OSError:
                    self._gemm = None
        self.backend: str = "little_gemm" if self._gemm is not None else "numpy"

        # Load .locr backbone and keep t2 weights packed (never resident as fp32)
        header, raw_tensors = load_locr(self.locr_path)
        self.config: dict[str, Any] = dict(header["config"])
        self.img_size = int(self.config["img_size"])
        self.patch_size = int(self.config["patch_size"])
        self.stride = int(self.config["stride"])
        self.padding = int(self.config["padding"])
        self.hidden = int(self.config["hidden"])
        self.n_heads = int(self.config["n_heads"])
        self.head_dim = self.hidden // self.n_heads
        self.n_layers = int(self.config["n_layers"])
        self.ffn = int(self.config["ffn"])
        self.embed_dim = int(self.config["embed_dim"])
        self.eps = float(self.config["eps"])
        self.ternary = bool(self.config["ternary"])
        self.quant_mode = str(self.config.get("quant_mode", "t2"))
        self.final_cls_only = bool(self.config["final_cls_only"])
        self._attn_scale = 1.0 / math.sqrt(float(self.head_dim))

        self.grid_size = (self.img_size + 2 * self.padding - self.patch_size) // self.stride + 1
        self.n_patches = self.grid_size * self.grid_size
        self.seq_len = self.n_patches + 1

        # Store fp32 non-quant weights and packed t2/q8 weights separately
        self._fp32_weights: dict[str, np.ndarray] = {}
        self._t2_weights: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = {}
        self._q8_weights: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = {}

        for entry in header["tensors"]:
            name = entry["name"]
            fmt = entry["format"]
            if fmt == "fp32":
                self._fp32_weights[name] = np.ascontiguousarray(raw_tensors[name], dtype=np.float32)
            elif fmt == "t2":
                wp = np.ascontiguousarray(raw_tensors[f"{name}.packed"], dtype=np.uint8)
                ws = np.ascontiguousarray(raw_tensors[f"{name}.scales"], dtype="<f2")
                ws_u16 = np.ascontiguousarray(ws.view(np.uint16))
                self._t2_weights[name] = (
                    wp,
                    ws,
                    ws_u16,
                    int(entry["out_features"]),
                    int(entry["in_features"]),
                )
            elif fmt == "q8":
                wq = np.ascontiguousarray(raw_tensors[f"{name}.packed"], dtype=np.int8)
                ws = np.ascontiguousarray(raw_tensors[f"{name}.scales"], dtype="<f2")
                ws_u16 = np.ascontiguousarray(ws.view(np.uint16))
                self._q8_weights[name] = (
                    wq,
                    ws,
                    ws_u16,
                    int(entry["out_features"]),
                    int(entry["in_features"]),
                )
        del raw_tensors

        # Precompute patch slice views / offsets
        self._patch_embed_w = self._fp32_weights["patch_embed.weight"]
        self._cls_tok = self._fp32_weights["cls"].reshape(1, self.hidden)
        self._pos_emb = self._fp32_weights["pos"].reshape(self.seq_len, self.hidden)
        self._norm_w = self._fp32_weights["norm.weight"]
        self._embed_proj_w = self._fp32_weights.get("embed_proj.weight")

        # Load one or more .q8pack files and keep prototypes packed in q8
        wq_list: list[np.ndarray] = []
        ws_list: list[np.ndarray] = []
        self._entries: list[tuple[int, str, str]] = []
        char_to_id: dict[str, int] = {}
        used_char_ids: set[int] = set()
        next_char_id = 0
        cos_scale = float(self.config.get("cos_scale", 24.0))

        for pack_path in self.q8pack_paths:
            q8_header, wq, ws = load_q8pack(pack_path)
            if int(q8_header["embed_dim"]) != self.embed_dim:
                raise ValueError(
                    f"Pack {pack_path} embed_dim={q8_header['embed_dim']} != backbone embed_dim={self.embed_dim}"
                )
            cos_scale = float(q8_header.get("cos_scale", cos_scale))
            wq_list.append(np.ascontiguousarray(wq, dtype=np.int8))
            ws_list.append(np.ascontiguousarray(ws, dtype="<f2"))

            for item in q8_header["entries"]:
                ch = str(item["char"])
                pref_id = int(item["character_id"])
                script_id = str(item["script_id"])
                if ch in char_to_id:
                    cid = char_to_id[ch]
                else:
                    if pref_id >= 0 and pref_id not in used_char_ids:
                        cid = pref_id
                    else:
                        while next_char_id in used_char_ids:
                            next_char_id += 1
                        cid = next_char_id
                    char_to_id[ch] = cid
                    used_char_ids.add(cid)
                    next_char_id = max(next_char_id, cid + 1)
                self._entries.append((cid, ch, script_id))

        self.cos_scale = cos_scale
        self._wq = np.ascontiguousarray(np.concatenate(wq_list, axis=0), dtype=np.int8)
        self._ws = np.ascontiguousarray(np.concatenate(ws_list, axis=0), dtype="<f2")
        self._ws_u16 = self._ws.view(np.uint16)
        self.n_prototypes = int(self._wq.shape[0])
        self._unique_chars: bool = len(used_char_ids) == len(self._entries)

        # Pre-allocate reusable scratch buffers for single-glyph inference
        pad_dim = self.img_size + 2 * self.padding
        work_cols = max(3 * self.hidden, 2 * self.ffn)
        self._buf_padded = np.zeros((pad_dim, pad_dim), dtype=np.float32)
        self._buf_patches = np.empty(
            (self.n_patches, self.patch_size * self.patch_size), dtype=np.float32
        )
        self._buf_tokens = np.empty((self.seq_len, self.hidden), dtype=np.float32)
        self._buf_xn = np.empty((self.seq_len, self.hidden), dtype=np.float32)
        self._buf_work = np.empty((self.seq_len * work_cols,), dtype=np.float32)
        self._buf_attn_out = np.empty((self.seq_len, self.hidden), dtype=np.float32)
        self._buf_mlp_act = np.empty((self.seq_len, self.ffn), dtype=np.float32)
        self._buf_scores = np.empty((self.n_prototypes,), dtype=np.float32)

        # Bounded LRU caches
        self._emb_cache: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self._topk_cache: OrderedDict[tuple[bytes, int], list[dict[str, Any]]] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def clear_cache(self) -> None:
        self._emb_cache.clear()
        self._topk_cache.clear()

    def _preprocess_cell(self, cell_u8: np.ndarray) -> np.ndarray:
        arr = np.asarray(cell_u8)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.shape != (self.img_size, self.img_size):
            raise ValueError(
                f"Expected cell of shape ({self.img_size}, {self.img_size}), got {arr.shape}"
            )
        if arr.dtype == np.uint8:
            return arr.astype(np.float32) * (2.0 / 255.0) - 1.0
        return arr.astype(np.float32, copy=False)

    def _t2_linear(
        self,
        x: np.ndarray,
        wp: np.ndarray,
        ws: np.ndarray,
        ws_u16: np.ndarray,
        n_out: int,
        k_in: int,
        out: np.ndarray,
    ) -> np.ndarray:
        if self._gemm is not None:
            self._gemm.t2_gemm(x, wp, ws_u16, n_out, k_in, out, threads=1)
            return out
        w_f32 = unpack_t2_matrix(wp.tobytes(), ws, n_out, k_in)
        inp = _act_int8(x) if self.ternary else x
        np.matmul(inp, w_f32.T, out=out)
        return out

    def _q8_linear(
        self,
        x: np.ndarray,
        wq: np.ndarray,
        ws: np.ndarray,
        ws_u16: np.ndarray,
        n_out: int,
        k_in: int,
        out: np.ndarray,
    ) -> np.ndarray:
        if self._gemm is not None and self._gemm.has_q8_gemm:
            self._gemm.q8_gemm(x, wq, ws_u16, n_out, k_in, out, threads=1)
            return out
        nb = ws.shape[1]
        w_f32 = (
            wq.astype(np.float32).reshape(n_out, nb, BLOCK_Q8)
            * ws.astype(np.float32).reshape(n_out, nb, 1)
        ).reshape(n_out, k_in)
        inp = _act_int8(x) if self.ternary else x
        np.matmul(inp, w_f32.T, out=out)
        return out

    def _quant_linear(
        self,
        name: str,
        x: np.ndarray,
        out: np.ndarray,
        row_start: int | None = None,
        row_end: int | None = None,
    ) -> np.ndarray:
        q8_entry = self._q8_weights.get(name)
        if q8_entry is not None:
            wq, ws, ws_u16, n_out, k_in = q8_entry
            if row_start is not None or row_end is not None:
                wq = wq[row_start:row_end]
                ws = ws[row_start:row_end]
                ws_u16 = ws_u16[row_start:row_end]
                n_out = int(wq.shape[0])
            return self._q8_linear(x, wq, ws, ws_u16, n_out, k_in, out)
        wp, ws, ws_u16, n_out, k_in = self._t2_weights[name]
        if row_start is not None or row_end is not None:
            wp = wp[row_start:row_end]
            ws = ws[row_start:row_end]
            ws_u16 = ws_u16[row_start:row_end]
            n_out = int(wp.shape[0])
        return self._t2_linear(x, wp, ws, ws_u16, n_out, k_in, out)

    def _encode_uncached(self, cell_u8: np.ndarray) -> np.ndarray:
        img = self._preprocess_cell(cell_u8)
        p = self.padding
        if p > 0:
            self._buf_padded.fill(0.0)
            self._buf_padded[p : p + self.img_size, p : p + self.img_size] = img
            src = self._buf_padded
        else:
            src = img

        # Extract overlapping patches into pre-allocated _buf_patches (64 x 36)
        ps = self.patch_size
        st = self.stride
        gs = self.grid_size
        s0, s1 = src.strides
        patches_view = np.lib.stride_tricks.as_strided(
            src,
            shape=(gs, gs, ps, ps),
            strides=(st * s0, st * s1, s0, s1),
        )
        np.copyto(self._buf_patches.reshape(gs, gs, ps, ps), patches_view)

        # Patch embedding + CLS prepend + positional embedding
        self._buf_tokens[0] = self._cls_tok[0]
        np.matmul(self._buf_patches, self._patch_embed_w.T, out=self._buf_tokens[1:])
        np.add(self._buf_tokens, self._pos_emb, out=self._buf_tokens)

        t = self._buf_tokens
        h = self.hidden
        nh = self.n_heads
        hd = self.head_dim
        ffn = self.ffn
        seq = self.seq_len

        for i in range(self.n_layers):
            cls_only = self.final_cls_only and (i == self.n_layers - 1)
            n1_w = self._fp32_weights[f"blocks.{i}.n1.weight"]
            n2_w = self._fp32_weights[f"blocks.{i}.n2.weight"]
            qkv_name = f"blocks.{i}.attn.qkv.weight"
            out_name = f"blocks.{i}.attn.out.weight"
            gu_name = f"blocks.{i}.mlp.gate_up.weight"
            dn_name = f"blocks.{i}.mlp.down.weight"

            xn = _rmsnorm_into(t, n1_w, self.eps, self._buf_xn)

            if cls_only:
                # Q only for CLS token [1, h], K/V for all tokens [seq, 2*h] (contiguous views)
                q_out = self._buf_work[:h].reshape(1, h)
                kv_out = self._buf_work[h : h + seq * 2 * h].reshape(seq, 2 * h)
                self._quant_linear(qkv_name, xn[:1], q_out, row_end=h)
                self._quant_linear(qkv_name, xn, kv_out, row_start=h)

                q = q_out.reshape(1, nh, hd).transpose(1, 0, 2)  # [nh, 1, hd]
                k = kv_out[:, :h].reshape(seq, nh, hd).transpose(1, 0, 2)  # [nh, seq, hd]
                v = kv_out[:, h:].reshape(seq, nh, hd).transpose(1, 0, 2)  # [nh, seq, hd]
                attn_w = _softmax((q @ k.transpose(0, 2, 1)) * self._attn_scale, axis=-1)
                attn = (attn_w @ v).transpose(1, 0, 2).reshape(1, h)

                proj_out = self._buf_attn_out[:1]
                self._quant_linear(out_name, attn, proj_out)
                t_cls = t[:1] + proj_out

                xn2 = _rmsnorm_into(t_cls, n2_w, self.eps, self._buf_xn[:1])
                gu = self._buf_work[: 2 * ffn].reshape(1, 2 * ffn)
                self._quant_linear(gu_name, xn2, gu)
                act = _silu(gu[:, :ffn]) * gu[:, ffn:]
                mlp_out = self._buf_attn_out[:1]
                self._quant_linear(dn_name, act, mlp_out)
                t[:1] = t_cls + mlp_out
            else:
                qkv = self._buf_work[: seq * 3 * h].reshape(seq, 3 * h)
                self._quant_linear(qkv_name, xn, qkv)
                q = qkv[:, :h].reshape(seq, nh, hd).transpose(1, 0, 2)
                k = qkv[:, h : 2 * h].reshape(seq, nh, hd).transpose(1, 0, 2)
                v = qkv[:, 2 * h :].reshape(seq, nh, hd).transpose(1, 0, 2)
                attn_w = _softmax((q @ k.transpose(0, 2, 1)) * self._attn_scale, axis=-1)
                attn = (attn_w @ v).transpose(1, 0, 2).reshape(seq, h)

                self._quant_linear(out_name, attn, self._buf_attn_out)
                np.add(t, self._buf_attn_out, out=t)

                xn2 = _rmsnorm_into(t, n2_w, self.eps, self._buf_xn)
                gu = self._buf_work[: seq * 2 * ffn].reshape(seq, 2 * ffn)
                self._quant_linear(gu_name, xn2, gu)
                np.multiply(_silu(gu[:, :ffn]), gu[:, ffn:], out=self._buf_mlp_act)
                self._quant_linear(dn_name, self._buf_mlp_act, self._buf_attn_out)
                np.add(t, self._buf_attn_out, out=t)

        cls_out = _rmsnorm_into(t[:1], self._norm_w, self.eps, self._buf_xn[:1])[0]
        if self._embed_proj_w is not None:
            cls_out = cls_out @ self._embed_proj_w.T
        norm = float(np.linalg.norm(cls_out))
        emb = (cls_out / max(norm, 1e-12)).astype(np.float32, copy=True)
        return emb

    def encode(self, cell_u8: np.ndarray, *, bypass_cache: bool = False) -> np.ndarray:
        """Return L2-normalized fp32 embedding for a 32x32 uint8 cell."""
        if self.cache_size > 0 and not bypass_cache:
            key = np.ascontiguousarray(cell_u8).tobytes()
            cached = self._emb_cache.get(key)
            if cached is not None:
                self._emb_cache.move_to_end(key)
                self.cache_hits += 1
                return cached.copy()
            self.cache_misses += 1
            emb = self._encode_uncached(cell_u8)
            self._emb_cache[key] = emb
            if len(self._emb_cache) > self.cache_size:
                self._emb_cache.popitem(last=False)
            return emb.copy()
        return self._encode_uncached(cell_u8)

    def _score_prototypes(self, emb: np.ndarray) -> np.ndarray:
        """Compute cosine similarity against packed q8 prototypes without expanding full table."""
        if self._gemm is not None:
            self._gemm.q8_gemv(emb, self._wq, self._ws_u16, self._buf_scores, threads=1)
            return self._buf_scores

        n = self.n_prototypes
        d = self.embed_dim
        nb = d // BLOCK_Q8
        chunk = self.q8_chunk_size
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            wq_c = self._wq[start:end].astype(np.float32).reshape(end - start, nb, BLOCK_Q8)
            ws_c = self._ws[start:end].astype(np.float32).reshape(end - start, nb, 1)
            w_deq = (wq_c * ws_c).reshape(end - start, d)
            self._buf_scores[start:end] = w_deq @ emb
        return self._buf_scores

    def predict_topk(
        self,
        cell_u8: np.ndarray,
        top_k: int = 5,
        *,
        bypass_cache: bool = False,
    ) -> list[dict[str, Any]]:
        """Return top-k characters with multi-prototype max-aggregation across loaded packs."""
        k = max(1, int(top_k))
        cache_key: tuple[bytes, int] | None = None
        if self.cache_size > 0 and not bypass_cache:
            cache_key = (np.ascontiguousarray(cell_u8).tobytes(), k)
            cached = self._topk_cache.get(cache_key)
            if cached is not None:
                self._topk_cache.move_to_end(cache_key)
                self.cache_hits += 1
                return [dict(row) for row in cached]

        emb = self.encode(cell_u8, bypass_cache=bypass_cache)
        scores = self._score_prototypes(emb)
        n_proto = self.n_prototypes
        entries = self._entries

        if self._unique_chars:
            if k < n_proto:
                part = np.argpartition(scores, -k)
                top_idx = part[-k:]
                kth_score = scores[top_idx].min()
                if np.any(scores[part[:-k]] == kth_score):
                    top_idx = np.flatnonzero(scores >= kth_score)
                indices = top_idx.tolist()
            else:
                indices = range(n_proto)

            candidates = [
                (entries[idx][0], float(scores[idx]), entries[idx][1], entries[idx][2])
                for idx in indices
            ]
            candidates.sort(key=lambda item: (-item[1], item[0]))
            ranked = candidates[:k]
        else:
            m = min(n_proto, max(32, 8 * k))
            if m < n_proto:
                part = np.argpartition(scores, -m)
                cand_idx = part[-m:]
                mth_score = scores[cand_idx].min()
                if np.any(scores[part[:-m]] == mth_score):
                    cand_idx = np.flatnonzero(scores >= mth_score)
                indices = cand_idx.tolist()
            else:
                indices = range(n_proto)

            best_by_char: dict[int, tuple[float, str, str]] = {}
            for idx in indices:
                char_id, ch, script_id = entries[idx]
                sc = float(scores[idx])
                prev = best_by_char.get(char_id)
                if prev is None or sc > prev[0]:
                    best_by_char[char_id] = (sc, ch, script_id)

            if len(best_by_char) < k and m < n_proto:
                for idx, (char_id, ch, script_id) in enumerate(entries):
                    sc = float(scores[idx])
                    prev = best_by_char.get(char_id)
                    if prev is None or sc > prev[0]:
                        best_by_char[char_id] = (sc, ch, script_id)

            ranked_items = sorted(best_by_char.items(), key=lambda item: (-item[1][0], item[0]))[:k]
            ranked = [(cid, sc, ch, script_id) for cid, (sc, ch, script_id) in ranked_items]

        result = [
            {
                "character_id": int(cid),
                "char": ch,
                "score": float(sc),
                "script_id": script_id,
            }
            for cid, sc, ch, script_id in ranked
        ]

        if cache_key is not None:
            self._topk_cache[cache_key] = [dict(row) for row in result]
            if len(self._topk_cache) > self.cache_size:
                self._topk_cache.popitem(last=False)

        return result

    def memory_footprint_bytes(self) -> dict[str, int]:
        """Report exact resident byte footprint of backbone, packed q8 prototypes, and scratch."""
        backbone_fp32 = sum(arr.nbytes for arr in self._fp32_weights.values())
        backbone_t2 = sum(wp.nbytes + ws.nbytes for wp, ws, _, _, _ in self._t2_weights.values())
        backbone_q8 = sum(wq.nbytes + ws.nbytes for wq, ws, _, _, _ in self._q8_weights.values())
        backbone_bytes = backbone_fp32 + backbone_t2 + backbone_q8
        prototype_bytes = int(self._wq.nbytes + self._ws.nbytes)
        scratch_bytes = int(
            self._buf_padded.nbytes
            + self._buf_patches.nbytes
            + self._buf_tokens.nbytes
            + self._buf_xn.nbytes
            + self._buf_work.nbytes
            + self._buf_attn_out.nbytes
            + self._buf_mlp_act.nbytes
            + self._buf_scores.nbytes
        )
        return {
            "backbone_fp32_bytes": backbone_fp32,
            "backbone_t2_bytes": backbone_t2,
            "backbone_q8_bytes": backbone_q8,
            "backbone_bytes": backbone_bytes,
            "prototype_q8_bytes": prototype_bytes,
            "scratch_bytes": scratch_bytes,
            "total_bytes": backbone_bytes + prototype_bytes + scratch_bytes,
        }

    def benchmark(self, n_iters: int = 50, top_k: int = 5) -> dict[str, Any]:
        """Measure warm per-glyph latency (cache bypassed) and report active backend."""
        rng = np.random.default_rng(42)
        sample = rng.integers(0, 256, size=(self.img_size, self.img_size), dtype=np.uint8)

        # Warmup
        for _ in range(5):
            self.predict_topk(sample, top_k=top_k, bypass_cache=True)

        latencies_ms: list[float] = []
        for _ in range(max(1, int(n_iters))):
            t0 = time.perf_counter()
            self.predict_topk(sample, top_k=top_k, bypass_cache=True)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        return {
            "backend": self.backend,
            "n_iters": int(n_iters),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "mean_ms": float(np.mean(arr)),
        }
