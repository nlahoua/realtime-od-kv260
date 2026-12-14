#!/usr/bin/env python3
"""Calibrated 47-layer MobileNetV1-SSD PTQ compiler for kv260_od_dpu v2.

Compiles MobileNetV1-SSD (conv0 + conv1/dw..conv13 + conv14_1..conv17_2 + 6x loc/conf
SSD heads = 47 convolutional layers) into a single sequential KVOD v2 binary pack
containing a 47-entry template command list (kv260_od_cmd_t), 6 HeadMeta descriptors,
and an NC16HW-packed read-only weight/bias/qmult blob.

KVOD v2 Binary Layout (Little-Endian)
-------------------------------------
  [0x0000 .. 0x0040)  64 bytes   FileHeader (<7If8I)
  [0x0040 .. 0x01C0) 384 bytes   6 x HeadMeta (<9I6fI = 64 bytes each)
  [0x01C0 .. 0x0D80) 3008 bytes  47 x kv260_od_cmd_t template entries (<16I = 64 bytes each)
  [0x0D80 .. EOF)    blob_size   Read-only 16-byte-aligned W_q / b_q / qmult blob

Per-Core Arena Layout (each DPU core has its own arena at core_arena_base_words)
--------------------------------------------------------------------------------
  [0x000000 .. 0x200000)  2.0 MiB   Ping buffer   (ping_offset_words = 0)
  [0x200000 .. 0x400000)  2.0 MiB   Pong buffer   (pong_offset_words = 131072)
  [0x400000 .. 0x480000)  512 KiB   6x SSD Heads  (head_offset_words = 262144)
  [0x480000 .. 0x484000)   16 KiB   CmdTable      (cmd_table_offset_words = 294912)
  Total per-core arena size = 4,734,976 bytes (~4.52 MiB; ~9.03 MiB for Dual-Core)

C++ Runtime Patching Rule (DualDpuEngine)
-----------------------------------------
1. Copy the shared read-only `blob` (`blob_size_bytes`) once into CMA at
   `kWeightRegionOffBytes` (`blob_base_words = kWeightRegionOffBytes / 16`).
2. For each DPU core `c` with CMA arena base `core_arena_base_words`:
   - Copy the 47 template `kv260_od_cmd_t` structs into
     `cma_words[core_arena_base_words + hdr.cmd_table_offset_words]`.
   - Patch each command entry ONCE at load time:
       cmd.act_offset_words   += core_arena_base_words;
       cmd.out_offset_words   += core_arena_base_words;
       cmd.wgt_offset_words   += blob_base_words;
       cmd.bias_offset_words  += blob_base_words;
       cmd.qmult_offset_words += blob_base_words;
3. Per frame on Core `c`:
   - Write quantized BGR+13-pad `int8[H*W*16]` tensor to
     `cma_words[core_arena_base_words + hdr.ping_offset_words]`.
   - Launch `kv260_od_dpu` with:
       CMD_OFFSET_WORDS = core_arena_base_words + hdr.cmd_table_offset_words
       CMD_COUNT        = hdr.cmd_count  (47)
   - On completion, read the 6 head outputs from
     `core_arena_base_words + head[i].loc_offset_words` and `conf_offset_words`,
     dequantize with `head[i].loc_scale` and `head[i].conf_scale`, and decode SSD boxes.
"""

from __future__ import annotations

import argparse
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - verified on KV260 or mocked in unit tests
    cv2 = None  # type: ignore[assignment]


KVOD_MAGIC = 0x4B564F44  # 'KVOD'
KVOD_VERSION = 2
NUM_COMMANDS = 47
NUM_HEADS = 6
NUM_CLASSES = 21

OP_CONV1X1 = 0
OP_DWCONV3X3 = 1
OP_CONV3X3 = 2

RELU_NONE = 0
RELU_STD = 1
RELU_CLIP6 = 2

# Arena layout constants (in 128-bit = 16-byte words)
PING_OFFSET_WORDS = 0
PONG_OFFSET_WORDS = (2 * 1024 * 1024) // 16          # 131072 (2 MiB)
HEAD_OFFSET_WORDS = (4 * 1024 * 1024) // 16          # 262144 (4 MiB)
CMD_TABLE_OFFSET_WORDS = (4 * 1024 * 1024 + 512 * 1024) // 16  # 294912 (4.5 MiB)
ARENA_SIZE_BYTES = 4 * 1024 * 1024 + 512 * 1024 + 16 * 1024    # 4,734,976 bytes

FILE_HEADER_FMT = "<7If8I"   # 64 bytes
HEAD_META_FMT = "<9I6fI"     # 64 bytes
CMD_ENTRY_FMT = "<16I"       # 64 bytes (kv260_od_cmd_t)

# MobileNet-SSD PriorBox configuration from mobilenet_ssd.prototxt
SSD_HEAD_SPECS = [
    {
        "tap_layer": "conv11",
        "loc_name": "conv11_mbox_loc",
        "conf_name": "conv11_mbox_conf",
        "num_anchors": 3,
        "loc_ch_valid": 12,
        "loc_ch_padded": 16,
        "conf_ch_valid": 63,
        "conf_ch_padded": 64,
        "min_size": 60.0,
        "max_size": 0.0,
        "aspect_ratio_0": 2.0,
        "aspect_ratio_1": 0.0,
        "flip": 1,
        "clip": 0,
    },
    {
        "tap_layer": "conv13",
        "loc_name": "conv13_mbox_loc",
        "conf_name": "conv13_mbox_conf",
        "num_anchors": 6,
        "loc_ch_valid": 24,
        "loc_ch_padded": 32,
        "conf_ch_valid": 126,
        "conf_ch_padded": 128,
        "min_size": 105.0,
        "max_size": 150.0,
        "aspect_ratio_0": 2.0,
        "aspect_ratio_1": 3.0,
        "flip": 1,
        "clip": 0,
    },
    {
        "tap_layer": "conv14_2",
        "loc_name": "conv14_2_mbox_loc",
        "conf_name": "conv14_2_mbox_conf",
        "num_anchors": 6,
        "loc_ch_valid": 24,
        "loc_ch_padded": 32,
        "conf_ch_valid": 126,
        "conf_ch_padded": 128,
        "min_size": 150.0,
        "max_size": 195.0,
        "aspect_ratio_0": 2.0,
        "aspect_ratio_1": 3.0,
        "flip": 1,
        "clip": 0,
    },
    {
        "tap_layer": "conv15_2",
        "loc_name": "conv15_2_mbox_loc",
        "conf_name": "conv15_2_mbox_conf",
        "num_anchors": 6,
        "loc_ch_valid": 24,
        "loc_ch_padded": 32,
        "conf_ch_valid": 126,
        "conf_ch_padded": 128,
        "min_size": 195.0,
        "max_size": 240.0,
        "aspect_ratio_0": 2.0,
        "aspect_ratio_1": 3.0,
        "flip": 1,
        "clip": 0,
    },
    {
        "tap_layer": "conv16_2",
        "loc_name": "conv16_2_mbox_loc",
        "conf_name": "conv16_2_mbox_conf",
        "num_anchors": 6,
        "loc_ch_valid": 24,
        "loc_ch_padded": 32,
        "conf_ch_valid": 126,
        "conf_ch_padded": 128,
        "min_size": 240.0,
        "max_size": 285.0,
        "aspect_ratio_0": 2.0,
        "aspect_ratio_1": 3.0,
        "flip": 1,
        "clip": 0,
    },
    {
        "tap_layer": "conv17_2",
        "loc_name": "conv17_2_mbox_loc",
        "conf_name": "conv17_2_mbox_conf",
        "num_anchors": 6,
        "loc_ch_valid": 24,
        "loc_ch_padded": 32,
        "conf_ch_valid": 126,
        "conf_ch_padded": 128,
        "min_size": 285.0,
        "max_size": 300.0,
        "aspect_ratio_0": 2.0,
        "aspect_ratio_1": 3.0,
        "flip": 1,
        "clip": 0,
    },
]


@dataclass
class LayerSpec:
    """Sequential execution descriptor for one of the 47 MobileNet-SSD conv layers."""

    idx: int
    name: str
    calib_name: str
    op_mode: int
    width: int
    height: int
    in_ch: int
    out_ch: int
    stride: int
    relu_mode: int
    act_offset_words: int
    out_offset_words: int
    in_scale_src: str  # "data" or name of previous layer producing input tensor
    head_index: Optional[int] = None
    head_kind: Optional[str] = None  # "loc" or "conf"


def align16_words(byte_len: int) -> int:
    return (byte_len + 15) // 16


def out_dim_stride(dim: int, stride: int) -> int:
    return (dim + 1) // 2 if stride >= 2 else dim


def build_47_layer_schedule(input_size: int) -> Tuple[List[LayerSpec], List[Dict[str, int]]]:
    """Construct the exact 47-layer sequential command schedule with immediate head tapping.

    Ping-pong invariant:
      - `data` begins in Ping (PING_OFFSET_WORDS).
      - Every backbone/extra layer alternates Ping <-> Pong.
      - Tap layers (conv11, conv13, conv14_2, conv15_2, conv16_2, conv17_2) ALL land in
        Pong, their loc/conf heads read Pong and write dedicated HEADi_LOC / HEADi_CONF
        offsets, and the next backbone/extra layer reads Pong and writes Ping.
    """
    specs: List[LayerSpec] = []
    head_layouts: List[Dict[str, int]] = []
    head_cursor_words = HEAD_OFFSET_WORDS

    cur_w = input_size
    cur_h = input_size
    cur_buf = PING_OFFSET_WORDS
    next_buf = PONG_OFFSET_WORDS

    def flip_buf() -> Tuple[int, int]:
        nonlocal cur_buf, next_buf
        src = cur_buf
        dst = next_buf
        cur_buf, next_buf = dst, src
        return src, dst

    # Layer 0: conv0 (CONV3X3, s=2, in_ch=16 [3 BGR + 13 pad], out_ch=32, ReLU)
    src_off, dst_off = flip_buf()
    specs.append(LayerSpec(
        idx=0,
        name="conv0",
        calib_name="conv0/relu",
        op_mode=OP_CONV3X3,
        width=cur_w,
        height=cur_h,
        in_ch=16,
        out_ch=32,
        stride=2,
        relu_mode=RELU_STD,
        act_offset_words=src_off,
        out_offset_words=dst_off,
        in_scale_src="data",
    ))
    cur_w = out_dim_stride(cur_w, 2)
    cur_h = out_dim_stride(cur_h, 2)
    prev_tensor = "conv0"

    # Layers 1..26 (plus inline heads after conv11 and conv13): MobileNetV1 blocks 1..13
    dw_strides = {
        1: 1, 2: 2, 3: 1, 4: 2, 5: 1, 6: 2,
        7: 1, 8: 1, 9: 1, 10: 1, 11: 1, 12: 2, 13: 1,
    }
    in_ch_map = {
        1: 32, 2: 64, 3: 128, 4: 128, 5: 256, 6: 256,
        7: 512, 8: 512, 9: 512, 10: 512, 11: 512, 12: 512, 13: 1024,
    }
    out_ch_map = {
        1: 64, 2: 128, 3: 128, 4: 256, 5: 256, 6: 512,
        7: 512, 8: 512, 9: 512, 10: 512, 11: 512, 12: 1024, 13: 1024,
    }

    head_by_tap = {spec["tap_layer"]: (hi, spec) for hi, spec in enumerate(SSD_HEAD_SPECS)}

    def append_tap_heads(tap_name: str, tap_w: int, tap_h: int, tap_ch: int, tap_buf_words: int) -> None:
        nonlocal head_cursor_words
        hi, hspec = head_by_tap[tap_name]
        n_pix = tap_w * tap_h
        loc_words = (hspec["loc_ch_padded"] // 16) * n_pix
        conf_words = (hspec["conf_ch_padded"] // 16) * n_pix

        loc_off = head_cursor_words
        head_cursor_words += loc_words
        conf_off = head_cursor_words
        head_cursor_words += conf_words

        specs.append(LayerSpec(
            idx=len(specs),
            name=hspec["loc_name"],
            calib_name=hspec["loc_name"],
            op_mode=OP_CONV1X1,
            width=tap_w,
            height=tap_h,
            in_ch=tap_ch,
            out_ch=hspec["loc_ch_padded"],
            stride=1,
            relu_mode=RELU_NONE,
            act_offset_words=tap_buf_words,
            out_offset_words=loc_off,
            in_scale_src=tap_name,
            head_index=hi,
            head_kind="loc",
        ))
        specs.append(LayerSpec(
            idx=len(specs),
            name=hspec["conf_name"],
            calib_name=hspec["conf_name"],
            op_mode=OP_CONV1X1,
            width=tap_w,
            height=tap_h,
            in_ch=tap_ch,
            out_ch=hspec["conf_ch_padded"],
            stride=1,
            relu_mode=RELU_NONE,
            act_offset_words=tap_buf_words,
            out_offset_words=conf_off,
            in_scale_src=tap_name,
            head_index=hi,
            head_kind="conf",
        ))
        head_layouts.append({
            "head_index": hi,
            "grid_w": tap_w,
            "grid_h": tap_h,
            "loc_offset_words": loc_off,
            "conf_offset_words": conf_off,
        })

    for blk in range(1, 14):
        ci = in_ch_map[blk]
        co = out_ch_map[blk]
        st = dw_strides[blk]

        # Depthwise 3x3
        dw_name = f"conv{blk}/dw"
        src_off, dst_off = flip_buf()
        specs.append(LayerSpec(
            idx=len(specs),
            name=dw_name,
            calib_name=f"{dw_name}/relu",
            op_mode=OP_DWCONV3X3,
            width=cur_w,
            height=cur_h,
            in_ch=ci,
            out_ch=ci,
            stride=st,
            relu_mode=RELU_STD,
            act_offset_words=src_off,
            out_offset_words=dst_off,
            in_scale_src=prev_tensor,
        ))
        cur_w = out_dim_stride(cur_w, st)
        cur_h = out_dim_stride(cur_h, st)
        prev_tensor = dw_name

        # Pointwise 1x1
        pw_name = f"conv{blk}"
        src_off, dst_off = flip_buf()
        specs.append(LayerSpec(
            idx=len(specs),
            name=pw_name,
            calib_name=f"{pw_name}/relu",
            op_mode=OP_CONV1X1,
            width=cur_w,
            height=cur_h,
            in_ch=ci,
            out_ch=co,
            stride=1,
            relu_mode=RELU_STD,
            act_offset_words=src_off,
            out_offset_words=dst_off,
            in_scale_src=prev_tensor,
        ))
        prev_tensor = pw_name

        if pw_name in head_by_tap:
            assert dst_off == PONG_OFFSET_WORDS, f"Expected {pw_name} in Pong, got {dst_off}"
            append_tap_heads(pw_name, cur_w, cur_h, co, dst_off)

    # Extra SSD feature blocks: conv14_1/2 .. conv17_1/2
    ssd_blocks = [
        ("conv14_1", "conv14_2", 1024, 256, 512),
        ("conv15_1", "conv15_2", 512, 128, 256),
        ("conv16_1", "conv16_2", 256, 128, 256),
        ("conv17_1", "conv17_2", 256, 64, 128),
    ]
    for b1, b2, ci, mid_ch, co in ssd_blocks:
        src_off, dst_off = flip_buf()
        specs.append(LayerSpec(
            idx=len(specs),
            name=b1,
            calib_name=f"{b1}/relu",
            op_mode=OP_CONV1X1,
            width=cur_w,
            height=cur_h,
            in_ch=ci,
            out_ch=mid_ch,
            stride=1,
            relu_mode=RELU_STD,
            act_offset_words=src_off,
            out_offset_words=dst_off,
            in_scale_src=prev_tensor,
        ))
        prev_tensor = b1

        src_off, dst_off = flip_buf()
        specs.append(LayerSpec(
            idx=len(specs),
            name=b2,
            calib_name=f"{b2}/relu",
            op_mode=OP_CONV3X3,
            width=cur_w,
            height=cur_h,
            in_ch=mid_ch,
            out_ch=co,
            stride=2,
            relu_mode=RELU_STD,
            act_offset_words=src_off,
            out_offset_words=dst_off,
            in_scale_src=prev_tensor,
        ))
        cur_w = out_dim_stride(cur_w, 2)
        cur_h = out_dim_stride(cur_h, 2)
        prev_tensor = b2

        assert dst_off == PONG_OFFSET_WORDS, f"Expected {b2} in Pong, got {dst_off}"
        append_tap_heads(b2, cur_w, cur_h, co, dst_off)

    assert len(specs) == NUM_COMMANDS, f"Expected {NUM_COMMANDS} layers, got {len(specs)}"
    assert len(head_layouts) == NUM_HEADS, f"Expected {NUM_HEADS} heads, got {len(head_layouts)}"
    assert head_cursor_words <= CMD_TABLE_OFFSET_WORDS, (
        f"Head outputs ({head_cursor_words} words) overflow into CmdTable ({CMD_TABLE_OFFSET_WORDS} words)"
    )
    head_layouts.sort(key=lambda x: x["head_index"])
    return specs, head_layouts


def fuse_bn_scale(net, conv_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Extract and fuse Convolution + BatchNorm + Scale into (W_fp64, b_fp64)."""
    conv_blobs = net.getLayer(conv_name).blobs
    w = conv_blobs[0].astype(np.float64)
    b = np.zeros(w.shape[0], dtype=np.float64)
    if len(conv_blobs) > 1:
        b = conv_blobs[1].reshape(-1).astype(np.float64)

    bn_name = conv_name + "/bn"
    sc_name = conv_name + "/scale"
    try:
        bn_blobs = net.getLayer(bn_name).blobs
        sc_blobs = net.getLayer(sc_name).blobs
        mean = bn_blobs[0].reshape(-1).astype(np.float64)
        var = bn_blobs[1].reshape(-1).astype(np.float64)
        scale_factor = float(bn_blobs[2].reshape(-1)[0]) if len(bn_blobs) > 2 else 1.0
        if scale_factor != 0.0:
            mean = mean / scale_factor
            var = var / scale_factor
        gamma = sc_blobs[0].reshape(-1).astype(np.float64)
        beta = sc_blobs[1].reshape(-1).astype(np.float64)
        inv_std = gamma / np.sqrt(np.maximum(var, 1e-12) + 1e-5)
        w = w * inv_std.reshape((-1,) + (1,) * (w.ndim - 1))
        b = (b - mean) * inv_std + beta
    except Exception:
        pass
    return w, b


def pad_conv_weights_and_bias(
    w: np.ndarray, b: np.ndarray, target_in_ch: int, target_out_ch: int, op_mode: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-pad input/output channels to multiples of 16 for hardware NC16HW packing."""
    cur_co = w.shape[0]
    if b.shape[0] < target_out_ch:
        b_pad = np.zeros(target_out_ch, dtype=np.float64)
        b_pad[:cur_co] = b
    else:
        b_pad = b.copy()

    if op_mode == OP_DWCONV3X3:
        if cur_co < target_out_ch:
            w_pad = np.zeros((target_out_ch, 1, 3, 3), dtype=np.float64)
            w_pad[:cur_co] = w
            return w_pad, b_pad
        return w, b_pad

    cur_ci = w.shape[1]
    kh, kw = w.shape[2], w.shape[3]
    if cur_co == target_out_ch and cur_ci == target_in_ch:
        return w, b_pad

    w_pad = np.zeros((target_out_ch, target_in_ch, kh, kw), dtype=np.float64)
    w_pad[:cur_co, :cur_ci, :, :] = w
    return w_pad, b_pad


def quantize_layer_per_channel(
    w_fp: np.ndarray,
    b_fp: np.ndarray,
    s_in: float,
    s_out: float,
    shift_min: int = 15,
    shift_max: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute per-output-channel W_q (int8), b_q (int32), q_mult (uint16), and shift_bits.

    Guarantees:
      - W_q in [-127, 127]
      - b_q fits safely inside int32
      - max(q_mult) <= 32767
      - shift_bits in [15, 24] whenever max(M) * 2^15 <= 32767
    """
    co = w_fp.shape[0]
    w_flat = w_fp.reshape(co, -1)
    max_abs_w = np.max(np.abs(w_flat), axis=1)

    # Raise per-channel w_scale only if needed so b_q never overflows int32
    # (critical for near-zero/dead channels with nonzero bias).
    min_scale_for_bias = np.abs(b_fp) / (max(s_in, 1e-12) * 1.0e9)
    w_scale = np.maximum.reduce([
        max_abs_w / 127.0,
        min_scale_for_bias,
        np.full(co, 1e-12, dtype=np.float64),
    ])

    w_q = np.clip(np.round(w_fp / w_scale.reshape((-1,) + (1,) * (w_fp.ndim - 1))), -127, 127).astype(np.int8)
    b_q = np.clip(np.round(b_fp / (s_in * w_scale)), -2147483647, 2147483647).astype(np.int32)

    m_vec = (s_in * w_scale) / max(s_out, 1e-12)
    m_max = float(np.max(m_vec))

    chosen_shift = shift_min
    found = False
    for s in range(shift_max, shift_min - 1, -1):
        if m_max * (1 << s) <= 32767.499:
            chosen_shift = s
            found = True
            break
    if not found:
        # Fallback if m_max >= 1.0: pick largest shift >= 1 fitting <= 32767
        chosen_shift = 1
        for s in range(shift_min - 1, 0, -1):
            if m_max * (1 << s) <= 32767.499:
                chosen_shift = s
                break

    q_mult = np.clip(np.round(m_vec * float(1 << chosen_shift)), 0, 32767).astype(np.uint16)
    return w_q, b_q, q_mult, chosen_shift


def pack_conv1x1_wgt_nc16hw(w_q: np.ndarray) -> bytes:
    """Pack [CO, CI, 1, 1] int8 -> [CO/16, CI/16, 16(co), 16(ci)]."""
    co, ci = w_q.shape[0], w_q.shape[1]
    assert co % 16 == 0 and ci % 16 == 0
    w2 = w_q.reshape(co // 16, 16, ci // 16, 16).transpose(0, 2, 1, 3).copy()
    return w2.astype(np.int8).tobytes()


def pack_conv3x3_wgt_nc16hw(w_q: np.ndarray) -> bytes:
    """Pack [CO, CI, 3, 3] int8 -> [CO/16, CI/16, 9(ky*3+kx), 16(co), 16(ci)]."""
    co, ci, kh, kw = w_q.shape
    assert co % 16 == 0 and ci % 16 == 0 and kh == 3 and kw == 3
    w2 = w_q.reshape(co // 16, 16, ci // 16, 16, 9).transpose(0, 2, 4, 1, 3).copy()
    return w2.astype(np.int8).tobytes()


def pack_dwconv3x3_wgt_nc16hw(w_q: np.ndarray) -> bytes:
    """Pack [C, 1, 3, 3] int8 -> [C/16, 9(ky*3+kx), 16(c)]."""
    c = w_q.shape[0]
    assert c % 16 == 0 and w_q.shape[2:] == (3, 3)
    w2 = w_q.reshape(c // 16, 16, 9).transpose(0, 2, 1).copy()
    return w2.astype(np.int8).tobytes()


def calibrate_activations_from_video(
    net,
    layer_specs: Sequence[LayerSpec],
    video_path: Optional[Path],
    input_size: int,
    num_frames: int,
    percentile: float,
    synthetic_calib: bool,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Collect tensor-wide percentiles, per-channel ReLU ranges (for CLE), and SSD conf shifts."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for Caffe network calibration.")

    calib_names = [spec.calib_name for spec in layer_specs]
    relu_specs = {
        spec.calib_name: spec.name
        for spec in layer_specs
        if spec.relu_mode != RELU_NONE and spec.head_kind is None
    }
    conf_specs = {
        spec.calib_name: (spec.name, SSD_HEAD_SPECS[spec.head_index])
        for spec in layer_specs
        if spec.head_kind == "conf" and spec.head_index is not None
    }
    frames: List[np.ndarray] = []

    if not synthetic_calib and video_path is not None and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open calibration video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            indices = np.linspace(0, total - 1, min(num_frames, total), dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    frames.append(frame)
        else:
            while len(frames) < num_frames:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                frames.append(frame)
        cap.release()

    if not frames:
        if not synthetic_calib:
            raise RuntimeError(
                f"No frames loaded from {video_path}. Pass --synthetic-calib to allow synthetic fallback."
            )
        rng = np.random.default_rng(42)
        for i in range(num_frames):
            base = rng.integers(15, 240, size=(input_size, input_size, 3), dtype=np.uint8)
            cv2.rectangle(base, (20 + i * 2, 20), (100 + i * 2, 120), (220, 180, 60), -1)
            cv2.circle(base, (input_size // 2, input_size // 2), max(12, input_size // 6), (40, 200, 210), 3)
            frames.append(base)

    # Track max over sampled frames of per-frame percentile(|act|) + per-channel ReLU ranges
    peak_p: Dict[str, float] = {name: 0.0 for name in calib_names}
    ch_ranges: Dict[str, Optional[np.ndarray]] = {lname: None for lname in relu_specs.values()}
    conf_max_samples: Dict[str, List[np.ndarray]] = {name: [] for name in conf_specs}
    for frame in frames:
        blob = cv2.dnn.blobFromImage(
            frame, 0.007843, (input_size, input_size), (127.5, 127.5, 127.5), swapRB=False, crop=False
        )
        net.setInput(blob)
        outs = net.forward(calib_names)
        for name, arr in zip(calib_names, outs):
            val = float(np.percentile(np.abs(arr), percentile))
            if val > peak_p[name]:
                peak_p[name] = val
            if name in relu_specs:
                lname = relu_specs[name]
                rc = np.percentile(np.abs(arr[0]), percentile, axis=(1, 2)).astype(np.float64)
                prev_rc = ch_ranges[lname]
                ch_ranges[lname] = rc if prev_rc is None else np.maximum(prev_rc, rc)
            if name in conf_specs:
                _, hspec = conf_specs[name]
                na = hspec["num_anchors"]
                vc = hspec["conf_ch_valid"]
                m_a = arr[0, :vc].reshape(na, NUM_CLASSES, -1).max(axis=1)  # [na, H*W]
                conf_max_samples[name].append(m_a.astype(np.float64))

    # Convert activation range to int8 scale (range / 127.0)
    scales: Dict[str, float] = {"data": 1.0 / 127.0}
    conf_anchor_shifts: Dict[str, np.ndarray] = {}
    clean_ch_ranges: Dict[str, np.ndarray] = {}
    for spec in layer_specs:
        if spec.name in ch_ranges and ch_ranges[spec.name] is not None:
            clean_ch_ranges[spec.name] = ch_ranges[spec.name]  # type: ignore[assignment]
        if spec.calib_name in conf_specs and conf_max_samples[spec.calib_name]:
            lname, _ = conf_specs[spec.calib_name]
            all_m = np.concatenate(conf_max_samples[spec.calib_name], axis=1)  # [na, N_frames*H*W]
            lo = np.percentile(all_m, 5.0, axis=1)
            hi = np.percentile(all_m, 99.9, axis=1)
            # Softmax-invariant per-anchor bias shift: softmax(z + c_a) == softmax(z)
            c_a = -0.5 * (lo + hi)
            shifted_m = all_m + c_a[:, None]
            hi_s = float(np.percentile(shifted_m, 99.95))
            lo_s = float(np.percentile(shifted_m, 0.1))
            # Preserve a >= 10.0 logit margin below every anchor's winner (exp(-10) = 4.5e-5)
            conf_clip = max(14.0, hi_s * 1.15, abs(lo_s - 10.0))
            scales[lname] = conf_clip / 127.0
            conf_anchor_shifts[lname] = c_a
        else:
            act_max = max(peak_p[spec.calib_name], 1e-4)
            scales[spec.name] = act_max / 127.0
    return scales, conf_anchor_shifts, clean_ch_ranges


def compile_kvod_v2(
    prototxt: Path,
    caffemodel: Path,
    video_path: Optional[Path],
    out_path: Path,
    input_size: int = 300,
    calib_frames: int = 20,
    calib_percentile: float = 99.95,
    synthetic_calib: bool = False,
    report_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Calibrate and compile the 47-layer MobileNetV1-SSD pack into KVOD v2 format."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required to read Caffe weights and calibrate.")
    if not prototxt.exists():
        raise FileNotFoundError(f"Prototxt not found: {prototxt}")
    if not caffemodel.exists():
        raise FileNotFoundError(f"Caffemodel not found: {caffemodel}")

    net = cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))
    layer_specs, head_layouts = build_47_layer_schedule(input_size)
    act_scales, conf_anchor_shifts, ch_ranges = calibrate_activations_from_video(
        net=net,
        layer_specs=layer_specs,
        video_path=video_path,
        input_size=input_size,
        num_frames=calib_frames,
        percentile=calib_percentile,
        synthetic_calib=synthetic_calib,
    )

    # Extract all fused FP64 (W, b) before applying Activation-Guided CLE / SmoothQuant
    fused: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        spec.name: fuse_bn_scale(net, spec.name) for spec in layer_specs
    }
    consumers: Dict[str, List[LayerSpec]] = {}
    for spec in layer_specs:
        if spec.in_scale_src != "data":
            consumers.setdefault(spec.in_scale_src, []).append(spec)

    for spec in layer_specs:
        if spec.relu_mode == RELU_NONE or spec.head_kind is not None:
            continue
        cons = consumers.get(spec.name, [])
        if not cons or spec.name not in ch_ranges:
            continue
        r_c = ch_ranges[spec.name]
        valid_r = r_c[r_c > 1e-3]
        if valid_r.size == 0:
            continue
        r_target = float(np.median(valid_r))
        alpha = 1.0 if all(m.op_mode == OP_DWCONV3X3 for m in cons) else 0.5
        s_c = np.where(
            r_c > 1e-3,
            np.clip((r_c / max(r_target, 1e-4)) ** alpha, 0.1, 10.0),
            1.0,
        )
        w_l, b_l = fused[spec.name]
        c_valid = len(s_c)
        w_l[:c_valid] /= s_c.reshape((-1,) + (1,) * (w_l.ndim - 1))
        b_l[:c_valid] /= s_c
        for m in cons:
            w_m, _ = fused[m.name]
            if m.op_mode == OP_DWCONV3X3:
                w_m[:c_valid] *= s_c.reshape((-1, 1, 1, 1))
            else:
                w_m[:, :c_valid, :, :] *= s_c.reshape((1, -1, 1, 1))
        act_max_eq = float(np.max(r_c / s_c))
        act_scales[spec.name] = max(act_max_eq, 1e-4) / 127.0

    blob = bytearray()
    cmd_entries: List[bytes] = []
    layer_reports: List[Dict[str, object]] = []
    head_scales: Dict[int, Dict[str, float]] = {i: {} for i in range(NUM_HEADS)}

    for spec in layer_specs:
        w_fp, b_fp = fused[spec.name]
        if spec.name in conf_anchor_shifts:
            c_a = conf_anchor_shifts[spec.name]
            for a_idx in range(len(c_a)):
                b_fp[a_idx * NUM_CLASSES : (a_idx + 1) * NUM_CLASSES] += c_a[a_idx]
        w_pad, b_pad = pad_conv_weights_and_bias(w_fp, b_fp, spec.in_ch, spec.out_ch, spec.op_mode)

        s_in = act_scales[spec.in_scale_src]
        s_out = act_scales[spec.name]
        w_q, b_q, q_mult, shift_bits = quantize_layer_per_channel(w_pad, b_pad, s_in, s_out)

        if spec.op_mode == OP_DWCONV3X3:
            wgt_bytes = pack_dwconv3x3_wgt_nc16hw(w_q)
        elif spec.op_mode == OP_CONV3X3:
            wgt_bytes = pack_conv3x3_wgt_nc16hw(w_q)
        else:
            wgt_bytes = pack_conv1x1_wgt_nc16hw(w_q)

        bias_bytes = b_q.astype("<i4").tobytes()
        qmult_bytes = q_mult.astype("<u2").tobytes()

        assert len(blob) % 16 == 0
        wgt_off_words = len(blob) // 16
        blob.extend(wgt_bytes)
        while len(blob) % 16 != 0:
            blob.append(0)

        bias_off_words = len(blob) // 16
        blob.extend(bias_bytes)
        while len(blob) % 16 != 0:
            blob.append(0)

        qmult_off_words = len(blob) // 16
        blob.extend(qmult_bytes)
        while len(blob) % 16 != 0:
            blob.append(0)

        cmd = struct.pack(
            CMD_ENTRY_FMT,
            spec.op_mode,
            spec.width,
            spec.height,
            spec.in_ch,
            spec.out_ch,
            spec.stride,
            spec.act_offset_words,
            wgt_off_words,
            bias_off_words,
            qmult_off_words,
            spec.out_offset_words,
            shift_bits,
            spec.relu_mode,
            0,  # relu6_max (Standard ReLU used by MobileNet-SSD)
            0,  # reserved0
            0,  # reserved1
        )
        cmd_entries.append(cmd)

        if spec.head_index is not None and spec.head_kind is not None:
            head_scales[spec.head_index][spec.head_kind] = s_out

        layer_reports.append({
            "idx": spec.idx,
            "name": spec.name,
            "op_mode": spec.op_mode,
            "w": spec.width,
            "h": spec.height,
            "in_ch": spec.in_ch,
            "out_ch": spec.out_ch,
            "stride": spec.stride,
            "relu_mode": spec.relu_mode,
            "s_in": s_in,
            "s_out": s_out,
            "shift_bits": shift_bits,
            "qmult_max": int(np.max(q_mult)),
            "bias_min": int(np.min(b_q)),
            "bias_max": int(np.max(b_q)),
        })

    # Pack 6 x HeadMeta (64 bytes each)
    head_entries: List[bytes] = []
    for hi in range(NUM_HEADS):
        hspec = SSD_HEAD_SPECS[hi]
        hlay = head_layouts[hi]
        flags = (hspec["flip"] & 1) | ((hspec["clip"] & 1) << 1)
        head_entries.append(struct.pack(
            HEAD_META_FMT,
            hlay["grid_w"],
            hlay["grid_h"],
            hspec["num_anchors"],
            hspec["loc_ch_valid"],
            hspec["loc_ch_padded"],
            hspec["conf_ch_valid"],
            hspec["conf_ch_padded"],
            hlay["loc_offset_words"],
            hlay["conf_offset_words"],
            head_scales[hi]["loc"],
            head_scales[hi]["conf"],
            hspec["min_size"],
            hspec["max_size"],
            hspec["aspect_ratio_0"],
            hspec["aspect_ratio_1"],
            flags,
        ))

    header_bytes = struct.pack(
        FILE_HEADER_FMT,
        KVOD_MAGIC,
        KVOD_VERSION,
        NUM_COMMANDS,
        NUM_HEADS,
        input_size,
        input_size,
        16,
        act_scales["data"],
        PING_OFFSET_WORDS,
        PONG_OFFSET_WORDS,
        HEAD_OFFSET_WORDS,
        CMD_TABLE_OFFSET_WORDS,
        ARENA_SIZE_BYTES,
        len(blob),
        NUM_CLASSES,
        0,
    )
    assert len(header_bytes) == 64
    assert len(head_entries) == NUM_HEADS and all(len(e) == 64 for e in head_entries)
    assert len(cmd_entries) == NUM_COMMANDS and all(len(e) == 64 for e in cmd_entries)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(header_bytes)
        for he in head_entries:
            fh.write(he)
        for ce in cmd_entries:
            fh.write(ce)
        fh.write(blob)

    total_macs = 0
    for spec in layer_specs:
        ow = out_dim_stride(spec.width, spec.stride)
        oh = out_dim_stride(spec.height, spec.stride)
        if spec.op_mode == OP_CONV1X1:
            total_macs += ow * oh * spec.in_ch * spec.out_ch
        elif spec.op_mode == OP_DWCONV3X3:
            total_macs += ow * oh * spec.in_ch * 9
        else:
            total_macs += ow * oh * spec.in_ch * spec.out_ch * 9

    summary = {
        "out_path": str(out_path),
        "file_size_bytes": out_path.stat().st_size,
        "blob_size_bytes": len(blob),
        "input_size": input_size,
        "cmd_count": NUM_COMMANDS,
        "num_heads": NUM_HEADS,
        "total_macs": total_macs,
        "calib_percentile": calib_percentile,
        "calib_frames": calib_frames,
        "synthetic_calib": synthetic_calib,
        "layers": layer_reports,
    }
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile calibrated 47-layer MobileNetV1-SSD INT8 pack (KVOD v2) for kv260_od_dpu"
    )
    parser.add_argument("--prototxt", type=Path, default=Path("assets/models/mobilenet_ssd.prototxt"))
    parser.add_argument("--caffemodel", type=Path, default=Path("assets/models/mobilenet_ssd.caffemodel"))
    parser.add_argument("--video", type=Path, default=Path("assets/streams/urban_traffic_real.mp4"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--input-size", type=int, default=300, choices=[160, 224, 300])
    parser.add_argument("--all-resolutions", action="store_true", help="Compile 160, 224, and 300 packs")
    parser.add_argument("--calib-frames", type=int, default=20)
    parser.add_argument("--calib-percentile", type=float, default=99.95)
    parser.add_argument("--synthetic-calib", action="store_true", help="Fallback calibration without video")
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    prototxt = args.prototxt if args.prototxt.is_absolute() else (root / args.prototxt)
    caffemodel = args.caffemodel if args.caffemodel.is_absolute() else (root / args.caffemodel)
    video_path = args.video if args.video.is_absolute() else (root / args.video)

    sizes = [160, 224, 300] if args.all_resolutions else [args.input_size]
    for sz in sizes:
        if args.out is not None and not args.all_resolutions:
            out_path = args.out if args.out.is_absolute() else (root / args.out)
        else:
            out_path = root / f"assets/models/mobilenet_ssd_int8_{sz}.bin"

        rep_path = None
        if args.report_json is not None:
            rep_base = args.report_json if args.report_json.is_absolute() else (root / args.report_json)
            rep_path = rep_base if not args.all_resolutions else rep_base.with_stem(f"{rep_base.stem}_{sz}")

        summary = compile_kvod_v2(
            prototxt=prototxt,
            caffemodel=caffemodel,
            video_path=video_path,
            out_path=out_path,
            input_size=sz,
            calib_frames=args.calib_frames,
            calib_percentile=args.calib_percentile,
            synthetic_calib=args.synthetic_calib,
            report_json=rep_path,
        )
        shifts = [int(x["shift_bits"]) for x in summary["layers"]]
        qmax = max(int(x["qmult_max"]) for x in summary["layers"])
        print(
            f"[export_ssd_int8_dpu] {out_path.name}: "
            f"{summary['file_size_bytes'] / 1024:.1f} KB "
            f"(blob {summary['blob_size_bytes'] / 1024:.1f} KB), "
            f"47 layers, {summary['total_macs'] / 1e6:.2f}M MACs, "
            f"shift_bits=[{min(shifts)}..{max(shifts)}], max_qmult={qmax}"
        )


if __name__ == "__main__":
    main()
