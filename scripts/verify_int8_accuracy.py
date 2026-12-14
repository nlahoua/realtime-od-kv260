#!/usr/bin/env python3
"""Bit-exact KVOD v2 integer simulator & accuracy auditor for MobileNetV1-SSD.

Loads a KVOD v2 `.bin` pack produced by `export_ssd_int8_dpu.py`, executes all 47
layers using exact `kv260_od_dpu.cpp` integer arithmetic (`quantize_clamp_i8`,
`NC16HW` Ping/Pong/Head arena memory), decodes the 6 SSD heads + PriorBoxes +
Softmax + NMS, and compares detections against FP32 `cv2.dnn` MobileNet-SSD on
sampled frames of `urban_traffic_real.mp4`.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


KVOD_MAGIC = 0x4B564F44
KVOD_VERSION = 2
NUM_CLASSES = 21

OP_CONV1X1 = 0
OP_DWCONV3X3 = 1
OP_CONV3X3 = 2

RELU_NONE = 0
RELU_STD = 1
RELU_CLIP6 = 2

FILE_HEADER_FMT = "<7If8I"
HEAD_META_FMT = "<9I6fI"
CMD_ENTRY_FMT = "<16I"

VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair",
    "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]


@dataclass
class KvodHeader:
    magic: int
    version: int
    cmd_count: int
    num_heads: int
    input_width: int
    input_height: int
    input_channels: int
    input_scale: float
    ping_offset_words: int
    pong_offset_words: int
    head_offset_words: int
    cmd_table_offset_words: int
    arena_size_bytes: int
    blob_size_bytes: int
    num_classes: int
    reserved: int


@dataclass
class HeadMeta:
    grid_w: int
    grid_h: int
    num_anchors: int
    loc_ch_valid: int
    loc_ch_padded: int
    conf_ch_valid: int
    conf_ch_padded: int
    loc_offset_words: int
    conf_offset_words: int
    loc_scale: float
    conf_scale: float
    min_size: float
    max_size: float
    aspect_ratio_0: float
    aspect_ratio_1: float
    flags: int


@dataclass
class DpuCommand:
    op_mode: int
    width: int
    height: int
    in_ch: int
    out_ch: int
    stride: int
    act_offset_words: int
    wgt_offset_words: int
    bias_offset_words: int
    qmult_offset_words: int
    out_offset_words: int
    shift_bits: int
    relu_mode: int
    relu6_max: int
    reserved0: int
    reserved1: int


@dataclass
class KvodPack:
    header: KvodHeader
    heads: List[HeadMeta]
    cmds: List[DpuCommand]
    blob: bytes


def load_kvod_v2(pack_path: Path) -> KvodPack:
    """Parse and validate a KVOD v2 binary pack."""
    data = pack_path.read_bytes()
    hdr_sz = struct.calcsize(FILE_HEADER_FMT)
    head_sz = struct.calcsize(HEAD_META_FMT)
    cmd_sz = struct.calcsize(CMD_ENTRY_FMT)
    if len(data) < hdr_sz:
        raise ValueError(f"Truncated KVOD file: {len(data)} bytes")

    hdr = KvodHeader(*struct.unpack_from(FILE_HEADER_FMT, data, 0))
    if hdr.magic != KVOD_MAGIC:
        raise ValueError(f"Invalid magic 0x{hdr.magic:08X} (expected 0x{KVOD_MAGIC:08X})")
    if hdr.version != KVOD_VERSION:
        raise ValueError(f"Unsupported KVOD version {hdr.version} (expected {KVOD_VERSION})")

    expected_meta_end = hdr_sz + hdr.num_heads * head_sz + hdr.cmd_count * cmd_sz
    if len(data) < expected_meta_end + hdr.blob_size_bytes:
        raise ValueError("KVOD file truncated before end of weight blob")

    heads: List[HeadMeta] = []
    off = hdr_sz
    for _ in range(hdr.num_heads):
        heads.append(HeadMeta(*struct.unpack_from(HEAD_META_FMT, data, off)))
        off += head_sz

    cmds: List[DpuCommand] = []
    for _ in range(hdr.cmd_count):
        cmds.append(DpuCommand(*struct.unpack_from(CMD_ENTRY_FMT, data, off)))
        off += cmd_sz

    blob = data[off : off + hdr.blob_size_bytes]
    return KvodPack(header=hdr, heads=heads, cmds=cmds, blob=blob)


def quantize_clamp_i8(
    acc: np.ndarray,
    bias: np.ndarray,
    qmult: np.ndarray,
    shift_bits: int,
    relu_mode: int,
    relu6_max: int = 0,
) -> np.ndarray:
    """Bit-exact replica of `quantize_clamp_i8` in hardware/hls/kv260_od_dpu.cpp."""
    sum_i64 = acc.astype(np.int64) + bias.astype(np.int64)
    prod = sum_i64 * qmult.astype(np.int64)
    if shift_bits > 0:
        rnd = np.int64(1) << (shift_bits - 1)
        q = (prod + rnd) >> shift_bits
    else:
        q = prod

    lo = -128 if relu_mode == RELU_NONE else 0
    hi = relu6_max if (relu_mode == RELU_CLIP6 and 0 < relu6_max < 127) else 127
    return np.clip(q, lo, hi).astype(np.int8)


def pack_chw_to_nc16hw_words(tensor_chw: np.ndarray) -> np.ndarray:
    """Pack [C, H, W] int8 (C % 16 == 0) into [(C/16)*H*W, 16] uint8/int8 words."""
    c, h, w = tensor_chw.shape
    assert c % 16 == 0
    cg = c // 16
    # [cg, 16, h, w] -> [cg, h, w, 16] -> [cg * h * w, 16]
    return tensor_chw.reshape(cg, 16, h, w).transpose(0, 2, 3, 1).reshape(-1, 16).astype(np.int8)


def unpack_nc16hw_words_to_chw(words: np.ndarray, offset_words: int, c: int, h: int, w: int) -> np.ndarray:
    """Unpack [(C/16)*H*W, 16] int8 words from arena into [C, H, W] int8."""
    assert c % 16 == 0
    cg = c // 16
    n_words = cg * h * w
    sl = words[offset_words : offset_words + n_words]
    return sl.reshape(cg, h, w, 16).transpose(0, 3, 1, 2).reshape(c, h, w)


def run_dpu_sim_frame(pack: KvodPack, bgr_img: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Simulate the 47-layer kv260_od_dpu command list bit-exactly on one BGR image.

    Returns (loc_heads_fp32, conf_heads_fp32) where each entry has shape [H*W*num_anchors, 4 or 21].
    """
    hdr = pack.header
    arena_words_count = hdr.arena_size_bytes // 16
    arena = np.zeros((arena_words_count, 16), dtype=np.int8)
    blob_u8 = np.frombuffer(pack.blob, dtype=np.uint8)

    # Preprocess input identically to cv2.dnn.blobFromImage(..., 0.007843, (W, H), (127.5,127.5,127.5), False, False)
    if cv2 is not None and (bgr_img.shape[1] != hdr.input_width or bgr_img.shape[0] != hdr.input_height):
        resized = cv2.resize(bgr_img, (hdr.input_width, hdr.input_height), interpolation=cv2.INTER_LINEAR)
    else:
        resized = bgr_img

    in_fp = (resized.astype(np.float32) - 127.5) * np.float32(0.007843)
    in_q = np.clip(np.round(in_fp / np.float32(hdr.input_scale)), -128, 127).astype(np.int8)
    in_chw = np.zeros((hdr.input_channels, hdr.input_height, hdr.input_width), dtype=np.int8)
    in_chw[:3] = in_q.transpose(2, 0, 1)  # BGR

    in_words = pack_chw_to_nc16hw_words(in_chw)
    arena[hdr.ping_offset_words : hdr.ping_offset_words + len(in_words)] = in_words

    for cmd in pack.cmds:
        ci, co = cmd.in_ch, cmd.out_ch
        h, w = cmd.height, cmd.width
        st = 2 if (cmd.op_mode != OP_CONV1X1 and cmd.stride >= 2) else 1
        out_w = (w + 1) // 2 if st == 2 else w
        out_h = (h + 1) // 2 if st == 2 else h

        act_chw = unpack_nc16hw_words_to_chw(arena, cmd.act_offset_words, ci, h, w)

        bias_byte_off = cmd.bias_offset_words * 16
        bias = np.frombuffer(blob_u8, dtype="<i4", count=co, offset=bias_byte_off).reshape(co, 1)
        qmult_byte_off = cmd.qmult_offset_words * 16
        qmult = np.frombuffer(blob_u8, dtype="<u2", count=co, offset=qmult_byte_off).reshape(co, 1)

        wgt_byte_off = cmd.wgt_offset_words * 16
        if cmd.op_mode == OP_CONV1X1:
            wgt_sz = (co // 16) * (ci // 16) * 16 * 16
            w_packed = np.frombuffer(blob_u8, dtype=np.int8, count=wgt_sz, offset=wgt_byte_off)
            w_mat = (
                w_packed.reshape(co // 16, ci // 16, 16, 16)
                .transpose(0, 2, 1, 3)
                .reshape(co, ci)
                .astype(np.float64)
            )
            a_mat = act_chw.reshape(ci, h * w).astype(np.float64)
            acc = (w_mat @ a_mat).astype(np.int32)
        elif cmd.op_mode == OP_CONV3X3:
            wgt_sz = (co // 16) * (ci // 16) * 9 * 16 * 16
            w_packed = np.frombuffer(blob_u8, dtype=np.int8, count=wgt_sz, offset=wgt_byte_off)
            # [CO/16, CI/16, 9, 16(co), 16(ci)] -> [CO, CI*9]
            w_mat = (
                w_packed.reshape(co // 16, ci // 16, 9, 16, 16)
                .transpose(0, 3, 1, 4, 2)
                .reshape(co, ci * 9)
                .astype(np.float64)
            )
            padded = np.pad(act_chw, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0)
            # Sliding window [ci, H_out_all, W_out_all, 3, 3] sliced at stride st
            win = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
            win = win[:, ::st, ::st, :, :]
            # Guard exact output shape matching (out_h, out_w)
            win = win[:, :out_h, :out_w, :, :]
            # [ci, out_h, out_w, 3, 3] -> [ci, 3, 3, out_h, out_w] -> [ci*9, out_h*out_w]
            a_col = win.transpose(0, 3, 4, 1, 2).reshape(ci * 9, out_h * out_w).astype(np.float64)
            acc = (w_mat @ a_col).astype(np.int32)
        elif cmd.op_mode == OP_DWCONV3X3:
            wgt_sz = (ci // 16) * 9 * 16
            w_packed = np.frombuffer(blob_u8, dtype=np.int8, count=wgt_sz, offset=wgt_byte_off)
            # [C/16, 9, 16(c)] -> [C, 3, 3]
            w_dw = w_packed.reshape(ci // 16, 9, 16).transpose(0, 2, 1).reshape(ci, 3, 3).astype(np.int32)
            padded = np.pad(act_chw, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0)
            win = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
            win = win[:, ::st, ::st, :, :][:, :out_h, :out_w, :, :]
            # [ci, out_h, out_w, 3, 3] * [ci, 1, 1, 3, 3] summed over (3, 4)
            acc = np.sum(win.astype(np.int32) * w_dw[:, None, None, :, :], axis=(3, 4)).reshape(co, out_h * out_w)
        else:
            raise ValueError(f"Unsupported op_mode {cmd.op_mode}")

        out_q = quantize_clamp_i8(acc, bias, qmult, cmd.shift_bits, cmd.relu_mode, cmd.relu6_max)
        out_words = pack_chw_to_nc16hw_words(out_q.reshape(co, out_h, out_w))
        arena[cmd.out_offset_words : cmd.out_offset_words + len(out_words)] = out_words

    loc_heads: List[np.ndarray] = []
    conf_heads: List[np.ndarray] = []
    for hm in pack.heads:
        loc_chw = unpack_nc16hw_words_to_chw(arena, hm.loc_offset_words, hm.loc_ch_padded, hm.grid_h, hm.grid_w)
        loc_valid = loc_chw[: hm.loc_ch_valid].transpose(1, 2, 0).reshape(-1, 4).astype(np.float32) * hm.loc_scale

        conf_chw = unpack_nc16hw_words_to_chw(arena, hm.conf_offset_words, hm.conf_ch_padded, hm.grid_h, hm.grid_w)
        conf_valid = (
            conf_chw[: hm.conf_ch_valid].transpose(1, 2, 0).reshape(-1, hdr.num_classes).astype(np.float32)
            * hm.conf_scale
        )
        loc_heads.append(loc_valid)
        conf_heads.append(conf_valid)

    return loc_heads, conf_heads


def generate_prior_boxes(heads: Sequence[HeadMeta], img_w: int, img_h: int) -> np.ndarray:
    """Generate SSD PriorBoxes [N_priors, 4] (xmin, ymin, xmax, ymax) matching Caffe/OpenCV."""
    priors_list: List[np.ndarray] = []
    for hm in heads:
        gw, gh = hm.grid_w, hm.grid_h
        step_x = float(img_w) / float(gw)
        step_y = float(img_h) / float(gh)

        box_sizes: List[Tuple[float, float]] = [(hm.min_size, hm.min_size)]
        if hm.max_size > 0.0:
            s_prime = math.sqrt(hm.min_size * hm.max_size)
            box_sizes.append((s_prime, s_prime))

        flip = bool(hm.flags & 1)
        for ar in (hm.aspect_ratio_0, hm.aspect_ratio_1):
            if ar <= 0.0 or abs(ar - 1.0) < 1e-6:
                continue
            sar = math.sqrt(ar)
            box_sizes.append((hm.min_size * sar, hm.min_size / sar))
            if flip:
                box_sizes.append((hm.min_size / sar, hm.min_size * sar))

        assert len(box_sizes) == hm.num_anchors, f"Prior count {len(box_sizes)} != {hm.num_anchors}"
        head_priors = np.zeros((gh, gw, hm.num_anchors, 4), dtype=np.float32)
        for y in range(gh):
            cy = (y + 0.5) * step_y / float(img_h)
            for x in range(gw):
                cx = (x + 0.5) * step_x / float(img_w)
                for a, (bw_px, bh_px) in enumerate(box_sizes):
                    hw = 0.5 * bw_px / float(img_w)
                    hh = 0.5 * bh_px / float(img_h)
                    head_priors[y, x, a, 0] = cx - hw
                    head_priors[y, x, a, 1] = cy - hh
                    head_priors[y, x, a, 2] = cx + hw
                    head_priors[y, x, a, 3] = cy + hh
        if hm.flags & 2:  # clip
            head_priors = np.clip(head_priors, 0.0, 1.0)
        priors_list.append(head_priors.reshape(-1, 4))

    return np.concatenate(priors_list, axis=0)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float, top_k: int) -> List[int]:
    """Single-class greedy NMS matching Caffe DetectionOutput."""
    if len(scores) == 0:
        return []
    order = np.argsort(-scores, kind="mergesort")[:top_k]
    keep: List[int] = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = max(0.0, float(boxes[i, 2] - boxes[i, 0])) * max(0.0, float(boxes[i, 3] - boxes[i, 1]))
        area_r = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-8)
        order = rest[iou <= iou_thresh]
    return keep


def decode_ssd_detections(
    loc_heads: Sequence[np.ndarray],
    conf_heads: Sequence[np.ndarray],
    priors: np.ndarray,
    conf_thresh: float = 0.25,
    nms_thresh: float = 0.45,
    top_k: int = 100,
    keep_top_k: int = 100,
) -> List[Dict[str, object]]:
    """Decode SSD CenterSize priors + Softmax + per-class NMS."""
    loc_all = np.concatenate(loc_heads, axis=0)
    conf_all = np.concatenate(conf_heads, axis=0)

    # Numerically stable softmax across classes
    conf_shift = conf_all - np.max(conf_all, axis=1, keepdims=True)
    exp_c = np.exp(np.clip(conf_shift, -80.0, 0.0))
    probs = exp_c / np.sum(exp_c, axis=1, keepdims=True)

    # Center-size decode with standard SSD variances [0.1, 0.1, 0.2, 0.2]
    p_cx = 0.5 * (priors[:, 0] + priors[:, 2])
    p_cy = 0.5 * (priors[:, 1] + priors[:, 3])
    p_w = priors[:, 2] - priors[:, 0]
    p_h = priors[:, 3] - priors[:, 1]

    cx = loc_all[:, 0] * 0.1 * p_w + p_cx
    cy = loc_all[:, 1] * 0.1 * p_h + p_cy
    bw = np.exp(np.clip(loc_all[:, 2] * 0.2, -10.0, 10.0)) * p_w
    bh = np.exp(np.clip(loc_all[:, 3] * 0.2, -10.0, 10.0)) * p_h

    decoded = np.stack([
        np.clip(cx - 0.5 * bw, 0.0, 1.0),
        np.clip(cy - 0.5 * bh, 0.0, 1.0),
        np.clip(cx + 0.5 * bw, 0.0, 1.0),
        np.clip(cy + 0.5 * bh, 0.0, 1.0),
    ], axis=1)

    dets: List[Dict[str, object]] = []
    num_classes = probs.shape[1]
    for cls_id in range(1, num_classes):  # skip background (0)
        scores = probs[:, cls_id]
        mask = scores >= conf_thresh
        if not np.any(mask):
            continue
        cls_boxes = decoded[mask]
        cls_scores = scores[mask]
        keep = nms_boxes(cls_boxes, cls_scores, nms_thresh, top_k)
        for k in keep:
            b = cls_boxes[k]
            if b[2] <= b[0] or b[3] <= b[1]:
                continue
            dets.append({
                "class_id": cls_id,
                "label": VOC_CLASSES[cls_id] if cls_id < len(VOC_CLASSES) else str(cls_id),
                "confidence": float(cls_scores[k]),
                "box": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
            })

    dets.sort(key=lambda d: float(d["confidence"]), reverse=True)
    return dets[:keep_top_k]


def compute_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-8)


def evaluate_detection_metrics(
    fp32_per_frame: Sequence[List[Dict[str, object]]],
    int8_per_frame: Sequence[List[Dict[str, object]]],
    iou_thresh: float = 0.5,
    op_conf_thresh: float = 0.25,
) -> Dict[str, object]:
    """Compute operating-point Precision/Recall/IoU and ranked VOC mAP@0.5 of INT8 vs FP32."""
    tp_total = 0
    fp_total = 0
    fn_total = 0
    matched_ious: List[float] = []

    # Per-class records for PR-curve AP@0.5 (uses all predictions >= pred_conf_thresh)
    gt_count_by_cls: Dict[int, int] = {}
    preds_by_cls: Dict[int, List[Tuple[float, int, List[float]]]] = {}

    for f_idx, (gt_list, pred_list) in enumerate(zip(fp32_per_frame, int8_per_frame)):
        used_gt = [False] * len(gt_list)
        for g in gt_list:
            cid = int(g["class_id"])
            gt_count_by_cls[cid] = gt_count_by_cls.get(cid, 0) + 1

        for p in sorted(pred_list, key=lambda x: float(x["confidence"]), reverse=True):
            cid = int(p["class_id"])
            pconf = float(p["confidence"])
            preds_by_cls.setdefault(cid, []).append((pconf, f_idx, p["box"]))  # type: ignore[arg-type]

            if pconf < op_conf_thresh:
                continue

            best_iou = 0.0
            best_gi = -1
            for gi, g in enumerate(gt_list):
                if used_gt[gi] or int(g["class_id"]) != cid:
                    continue
                iou = compute_iou_xyxy(p["box"], g["box"])  # type: ignore[arg-type]
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_thresh:
                used_gt[best_gi] = True
                tp_total += 1
                matched_ious.append(best_iou)
            else:
                fp_total += 1

        fn_total += sum(1 for u in used_gt if not u)

    # All-point interpolated AP@0.5 per GT class
    ap_by_class: Dict[str, float] = {}
    for cid, n_gt in sorted(gt_count_by_cls.items()):
        cls_preds = sorted(preds_by_cls.get(cid, []), key=lambda x: x[0], reverse=True)
        matched_gt_per_frame: Dict[int, List[bool]] = {
            f_idx: [False] * len(gt_list) for f_idx, gt_list in enumerate(fp32_per_frame)
        }
        tps = np.zeros(len(cls_preds), dtype=np.float64)
        fps = np.zeros(len(cls_preds), dtype=np.float64)

        for pi, (_conf, f_idx, pbox) in enumerate(cls_preds):
            best_iou = 0.0
            best_gi = -1
            for gi, g in enumerate(fp32_per_frame[f_idx]):
                if int(g["class_id"]) != cid or matched_gt_per_frame[f_idx][gi]:
                    continue
                iou = compute_iou_xyxy(pbox, g["box"])  # type: ignore[arg-type]
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_thresh:
                matched_gt_per_frame[f_idx][best_gi] = True
                tps[pi] = 1.0
            else:
                fps[pi] = 1.0

        tp_cum = np.cumsum(tps)
        fp_cum = np.cumsum(fps)
        rec = tp_cum / max(n_gt, 1)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        lbl = VOC_CLASSES[cid] if cid < len(VOC_CLASSES) else str(cid)
        ap_by_class[lbl] = ap

    precision = tp_total / max(tp_total + fp_total, 1) if (tp_total + fp_total) > 0 else (1.0 if fn_total == 0 else 0.0)
    recall = tp_total / max(tp_total + fn_total, 1) if (tp_total + fn_total) > 0 else 1.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    map50 = float(np.mean(list(ap_by_class.values()))) if ap_by_class else (1.0 if (tp_total + fp_total + fn_total) == 0 else 0.0)

    return {
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "mean_iou": round(mean_iou, 4),
        "map_at_50": round(map50, 4),
        "ap_by_class": {k: round(v, 4) for k, v in ap_by_class.items()},
    }


def run_accuracy_audit(
    pack_path: Path,
    prototxt: Path,
    caffemodel: Path,
    video_path: Path,
    num_frames: int = 20,
    gt_conf_thresh: float = 0.35,
    pred_conf_thresh: float = 0.10,
    op_conf_thresh: Optional[float] = None,
    nms_thresh: float = 0.45,
    out_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Run FP32 cv2.dnn vs bit-exact INT8 KVOD v2 comparison on sampled video frames."""
    if op_conf_thresh is None:
        op_conf_thresh = max(gt_conf_thresh * 0.70, 0.25)
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required to run accuracy audit against FP32 cv2.dnn.")

    pack = load_kvod_v2(pack_path)
    hdr = pack.header
    priors = generate_prior_boxes(pack.heads, hdr.input_width, hdr.input_height)
    net = cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(total - 1, 0), min(num_frames, max(total, 1)), dtype=int)

    fp32_dets_frames: List[List[Dict[str, object]]] = []
    int8_dets_frames: List[List[Dict[str, object]]] = []
    frame_indices: List[int] = []

    loc_cos_sims: List[float] = []
    conf_cos_sims: List[float] = []

    head_tensor_names = []
    for hm_name in ("conv11", "conv13", "conv14_2", "conv15_2", "conv16_2", "conv17_2"):
        head_tensor_names.append(f"{hm_name}_mbox_loc")
        head_tensor_names.append(f"{hm_name}_mbox_conf")

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        frame_indices.append(int(idx))

        blob = cv2.dnn.blobFromImage(
            frame, 0.007843, (hdr.input_width, hdr.input_height), (127.5, 127.5, 127.5), swapRB=False, crop=False
        )
        net.setInput(blob)
        outs = net.forward(["detection_out"] + head_tensor_names)
        det_out = outs[0][0, 0]

        fp32_dets: List[Dict[str, object]] = []
        for row in det_out:
            conf = float(row[2])
            cid = int(row[1])
            if conf < gt_conf_thresh or cid <= 0 or cid >= NUM_CLASSES:
                continue
            x1, y1, x2, y2 = [float(np.clip(v, 0.0, 1.0)) for v in row[3:7]]
            if x2 <= x1 or y2 <= y1:
                continue
            fp32_dets.append({
                "class_id": cid,
                "label": VOC_CLASSES[cid],
                "confidence": conf,
                "box": [x1, y1, x2, y2],
            })
        fp32_dets_frames.append(fp32_dets)

        # Bit-exact INT8 DPU simulation
        int8_loc, int8_conf = run_dpu_sim_frame(pack, frame)
        int8_dets = decode_ssd_detections(
            int8_loc, int8_conf, priors, conf_thresh=pred_conf_thresh, nms_thresh=nms_thresh
        )
        int8_dets_frames.append(int8_dets)

        # Compare flattened loc / conf logits against FP32 head tensors
        fp32_loc_flat = np.concatenate([
            outs[1 + 2 * i][0].transpose(1, 2, 0).reshape(-1) for i in range(len(pack.heads))
        ])
        int8_loc_flat = np.concatenate([x.reshape(-1) for x in int8_loc])
        denom_l = float(np.linalg.norm(fp32_loc_flat) * np.linalg.norm(int8_loc_flat))
        if denom_l > 1e-12:
            loc_cos_sims.append(float(np.dot(fp32_loc_flat, int8_loc_flat) / denom_l))

        # Normalize per-anchor logits by subtracting max logit per anchor (softmax-invariant)
        # and clipping inactive tail below -14.0 so constant anchor bias centering compares cleanly.
        fp32_conf_norm = np.concatenate([
            np.maximum(outs[2 + 2 * i][0].transpose(1, 2, 0).reshape(-1, hdr.num_classes)
                       - np.max(outs[2 + 2 * i][0].transpose(1, 2, 0).reshape(-1, hdr.num_classes), axis=1, keepdims=True), -14.0).reshape(-1)
            for i in range(len(pack.heads))
        ])
        int8_conf_norm = np.concatenate([
            np.maximum(x - np.max(x, axis=1, keepdims=True), -14.0).reshape(-1)
            for x in int8_conf
        ])
        denom_c = float(np.linalg.norm(fp32_conf_norm) * np.linalg.norm(int8_conf_norm))
        if denom_c > 1e-12:
            conf_cos_sims.append(float(np.dot(fp32_conf_norm, int8_conf_norm) / denom_c))

    cap.release()

    metrics = evaluate_detection_metrics(
        fp32_dets_frames, int8_dets_frames, iou_thresh=0.5, op_conf_thresh=op_conf_thresh
    )
    audit = {
        "pack_path": str(pack_path),
        "input_size": hdr.input_width,
        "cmd_count": hdr.cmd_count,
        "num_heads": hdr.num_heads,
        "frames_evaluated": len(frame_indices),
        "frame_indices": frame_indices,
        "gt_conf_thresh": gt_conf_thresh,
        "pred_conf_thresh": pred_conf_thresh,
        "op_conf_thresh": op_conf_thresh,
        "nms_thresh": nms_thresh,
        "fp32_total_detections": sum(len(x) for x in fp32_dets_frames),
        "int8_total_detections": sum(1 for fr in int8_dets_frames for d in fr if float(d["confidence"]) >= op_conf_thresh),
        "int8_pr_candidates": sum(len(x) for x in int8_dets_frames),
        "mean_loc_cosine_similarity": round(float(np.mean(loc_cos_sims)) if loc_cos_sims else 0.0, 5),
        "mean_conf_cosine_similarity": round(float(np.mean(conf_cos_sims)) if conf_cos_sims else 0.0, 5),
        **metrics,
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify KVOD v2 INT8 MobileNet-SSD pack against FP32 cv2.dnn")
    parser.add_argument("--pack", type=Path, default=Path("assets/models/mobilenet_ssd_int8_300.bin"))
    parser.add_argument("--prototxt", type=Path, default=Path("assets/models/mobilenet_ssd.prototxt"))
    parser.add_argument("--caffemodel", type=Path, default=Path("assets/models/mobilenet_ssd.caffemodel"))
    parser.add_argument("--video", type=Path, default=Path("assets/streams/urban_traffic_real.mp4"))
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--gt-conf-thresh", type=float, default=0.35)
    parser.add_argument("--pred-conf-thresh", type=float, default=0.10)
    parser.add_argument("--op-conf-thresh", type=float, default=0.25)
    parser.add_argument("--conf-thresh", type=float, default=None, help="Deprecated alias sets gt and op threshold")
    parser.add_argument("--nms-thresh", type=float, default=0.45)
    parser.add_argument("--out-json", type=Path, default=Path("data/processed/accuracy_audit.json"))
    args = parser.parse_args()

    gt_th = args.conf_thresh if args.conf_thresh is not None else args.gt_conf_thresh
    op_th = args.conf_thresh if args.conf_thresh is not None else args.op_conf_thresh

    root = Path(__file__).resolve().parent.parent
    pack_path = args.pack if args.pack.is_absolute() else (root / args.pack)
    prototxt = args.prototxt if args.prototxt.is_absolute() else (root / args.prototxt)
    caffemodel = args.caffemodel if args.caffemodel.is_absolute() else (root / args.caffemodel)
    video_path = args.video if args.video.is_absolute() else (root / args.video)
    out_json = args.out_json if args.out_json.is_absolute() else (root / args.out_json)

    audit = run_accuracy_audit(
        pack_path=pack_path,
        prototxt=prototxt,
        caffemodel=caffemodel,
        video_path=video_path,
        num_frames=args.frames,
        gt_conf_thresh=gt_th,
        pred_conf_thresh=args.pred_conf_thresh,
        op_conf_thresh=op_th,
        nms_thresh=args.nms_thresh,
        out_json=out_json,
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
