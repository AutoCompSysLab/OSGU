"""
mapping/feature_alignment.py
============================
Anchor-based Procrustes alignment for chunked IGGT inference.

When the input sequence is too large for a single IGGT forward, we must split
into chunks. Each chunk's part_feat lives in its own (rotated) feature space.
This module:

  1. Selects K anchor frames (FPS on poses + Laplacian quality filter).
  2. Builds chunks each containing all K anchors + a slice of new frames.
  3. Forwards each chunk through IGGT, extracting part_feat.
  4. Computes Procrustes orthogonal R per chunk (anchor features → chunk_0 ref).
  5. Applies R to all part_feat in that chunk → unified [N, H, W, D] feature
     stack in chunk_0's feature space.

The returned unified part_feat is directly compatible with `pool_features`
(which expects (H, W, D) per frame).

This module is NEW and used only by run_instance_clip_mapping_v7_7.py.
It does NOT modify or affect any other version (v7_5, v7_3, etc.).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ───────────────────────── Pose distance + anchor selection ─────────────────


def _laplacian_var(image_path: str) -> float:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def _pose_dist(p1: np.ndarray, p2: np.ndarray,
               alpha: float, beta: float) -> float:
    """Weighted (translation + geodesic rotation) distance between two 4x4 c2w poses."""
    t1, t2 = p1[:3, 3], p2[:3, 3]
    R1, R2 = p1[:3, :3], p2[:3, :3]
    t_d = float(np.linalg.norm(t1 - t2))
    R_rel = R1.T @ R2
    cos_th = float(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))
    r_d = float(np.arccos(cos_th))
    return alpha * t_d + beta * r_d


def select_anchors(
    rgb_paths: List[str],
    poses_c2w: np.ndarray,
    K: int = 10,
    alpha: float = 1.0,
    beta: float = 0.5,
    quality_trim_pct: float = 30.0,
) -> Tuple[List[int], np.ndarray]:
    """
    Anchor frame indices via Laplacian-quality filter + Greedy FPS on poses.

    Parameters
    ----------
    rgb_paths : List[str], length N
    poses_c2w : (N, 4, 4) ndarray of camera-to-world poses.
    K         : number of anchors to select.
    alpha     : weight for translation (in meters).
    beta      : weight for rotation (in radians).
    quality_trim_pct : drop bottom this percentile by Laplacian variance.

    Returns
    -------
    anchor_indices : sorted list[int] of length min(K, len(qualified))
    qualities      : (N,) Laplacian variance per frame (for diagnostics)
    """
    N = len(rgb_paths)
    if N == 0:
        return [], np.array([])

    qualities = np.array([_laplacian_var(p) for p in rgb_paths], dtype=np.float32)
    q_thresh = float(np.percentile(qualities, quality_trim_pct))
    qualified = [i for i, q in enumerate(qualities) if q >= q_thresh]
    if not qualified:
        qualified = list(range(N))
    logger.info(
        f"select_anchors: {len(qualified)}/{N} qualified frames "
        f"(Laplacian var ≥ {q_thresh:.2f})"
    )

    selected = [qualified[0]]
    while len(selected) < K:
        best_i, best_d = -1, -1.0
        for i in qualified:
            if i in selected:
                continue
            min_d = min(_pose_dist(poses_c2w[i], poses_c2w[s], alpha, beta)
                        for s in selected)
            if min_d > best_d:
                best_d, best_i = min_d, i
        if best_i == -1:
            break
        selected.append(best_i)

    return sorted(selected), qualities


# ───────────────────────── Chunk construction ──────────────────────────────


def build_chunks(
    N: int,
    anchor_indices: List[int],
    chunk_size: int,
    K_anchor: int,
) -> List[Dict]:
    """
    Each chunk = anchors + (chunk_size - K_anchor) new frames.

    Returns
    -------
    list of dicts: { "anchor_local": [..K], "new_local": [...], "global_idx": [...] }
    where global_idx is the list of N-frame indices in this chunk
    (anchors first, then non-anchor new frames).
    """
    new_per_chunk = chunk_size - K_anchor
    if new_per_chunk <= 0:
        raise ValueError(
            f"chunk_size ({chunk_size}) must exceed K_anchor ({K_anchor})"
        )
    non_anchor = [i for i in range(N) if i not in anchor_indices]
    chunks: List[Dict] = []
    for ci in range(0, len(non_anchor), new_per_chunk):
        chunk_new = non_anchor[ci:ci + new_per_chunk]
        gi = list(anchor_indices) + chunk_new
        chunks.append({
            "anchor_local": list(range(len(anchor_indices))),
            "new_local":    list(range(len(anchor_indices), len(gi))),
            "global_idx":   gi,
        })
    return chunks


# ───────────────────────── Procrustes alignment ────────────────────────────


def procrustes_orthogonal(X_src: np.ndarray, X_dst: np.ndarray) -> np.ndarray:
    """
    Find orthogonal R minimizing ||X_src @ R - X_dst||_F.
    Both X_src, X_dst : (N, D)
    Returns R : (D, D)
    """
    M = X_src.T @ X_dst
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt = Vt.copy()
        Vt[-1] *= -1
        R = U @ Vt
    return R.astype(np.float32)


def _pool_anchor_mask_features(
    feat: np.ndarray,
    anchor_masks: Dict[int, List[np.ndarray]],
    anchor_indices: List[int],
) -> np.ndarray:
    """
    Pool part_feat on fixed anchor masks.

    `feat` is a chunk feature tensor whose first K entries correspond to
    `anchor_indices`. Masks are defined in the same feature resolution.
    """
    from mapping.feature_pooling import pool_features

    pooled: List[np.ndarray] = []
    for local_a, global_a in enumerate(anchor_indices):
        for mask in anchor_masks.get(int(global_a), []):
            if mask.shape[:2] != feat.shape[1:3]:
                continue
            ft = pool_features(feat[local_a], mask, method="weighted_mean")
            if ft is None:
                continue
            arr = ft.detach().cpu().numpy().astype(np.float32)
            if np.isfinite(arr).all():
                pooled.append(arr)
    if not pooled:
        return np.empty((0, feat.shape[-1]), dtype=np.float32)
    X = np.stack(pooled, axis=0)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    return X.astype(np.float32)


# ───────────────────────── IGGT chunked inference ──────────────────────────


def _forward_iggt_chunk(
    model,
    rgb_paths_chunk: List[str],
    image_size: Tuple[int, int],
    device: str,
) -> np.ndarray:
    """
    Run IGGT on one chunk → return part_feat as (S, H, W, D) numpy float32.
    L2-normalized along the feature axis.
    """
    from iggt.utils.load_fn import load_and_preprocess_images

    images = load_and_preprocess_images(
        rgb_paths_chunk, mode="resize", resize_target_size=image_size,
    ).to(device)
    dtype = (torch.bfloat16
             if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
             else torch.float16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        with torch.nn.attention.sdpa_kernel([
            torch.nn.attention.SDPBackend.FLASH_ATTENTION,
            torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
            torch.nn.attention.SDPBackend.MATH,
        ]):
            preds = model(images)

    pf = preds["part_feat"]
    if pf.dim() == 5:
        pf = pf.squeeze(0)
    # (S, D, H, W) → (S, H, W, D)
    pf = pf.permute(0, 2, 3, 1).float().cpu()
    pf = F.normalize(pf, dim=3)
    return pf.numpy()


def compute_unified_part_feat(
    model,
    rgb_paths: List[str],
    poses_c2w: np.ndarray,
    chunk_size: int,
    K_anchor: int = 10,
    image_size: Tuple[int, int] = (504, 336),
    device: str = "cuda",
    pose_alpha: float = 1.0,
    pose_beta: float = 0.5,
    quality_trim_pct: float = 30.0,
    return_diagnostics: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """
    Build a unified part_feat stack [N, H, W, D] in chunk_0's reference space.

    Pipeline:
      1. Select K anchor frames from the full sequence.
      2. Build chunks: each = K anchors + slice of non-anchor frames.
      3. For each chunk: IGGT forward → part_feat (S, H, W, D).
      4. Compute R per chunk (anchor features in this chunk → chunk_0's anchor features).
      5. Apply R element-wise to every feature vector in this chunk.
      6. Place into unified[global_idx] for non-anchor frames; for anchor frames,
         use chunk_0's value (consistent reference).

    Returns
    -------
    unified : (N, H, W, D) float32
    diag    : dict (anchor_indices, residuals, qualities, num_chunks, ...)
    """
    N = len(rgb_paths)
    H, W = image_size[1], image_size[0]

    # Step 1: anchor selection
    anchor_indices, qualities = select_anchors(
        rgb_paths, poses_c2w, K=K_anchor,
        alpha=pose_alpha, beta=pose_beta,
        quality_trim_pct=quality_trim_pct,
    )
    K = len(anchor_indices)
    if K == 0:
        raise RuntimeError("no anchor frames could be selected")
    logger.info(f"anchors selected (global indices): {anchor_indices}")

    # Step 2: build chunks
    chunks = build_chunks(N, anchor_indices, chunk_size, K)
    num_chunks = len(chunks)
    logger.info(
        f"chunks built: {num_chunks} chunks of size "
        f"{[len(c['global_idx']) for c in chunks]}"
    )

    # Step 3: forward each chunk
    chunk_feats: List[np.ndarray] = []   # each (S_i, H, W, D)
    for ci, chunk in enumerate(chunks):
        local_paths = [rgb_paths[i] for i in chunk["global_idx"]]
        logger.info(f"  IGGT forward chunk {ci+1}/{num_chunks} "
                    f"(size {len(local_paths)})...")
        feat = _forward_iggt_chunk(model, local_paths, image_size, device)
        chunk_feats.append(feat)
        torch.cuda.empty_cache()

    D = chunk_feats[0].shape[-1]

    # Step 4: Procrustes — chunk_0 = reference (R = identity)
    Rs: List[np.ndarray] = [np.eye(D, dtype=np.float32)]
    residuals: List[float] = [0.0]
    anchor_feat_ref = chunk_feats[0][:K]                              # (K, H, W, D)
    X_ref_2d = anchor_feat_ref.reshape(-1, D)                         # (K*H*W, D)

    for ci in range(1, num_chunks):
        anchor_feat_k = chunk_feats[ci][:K]                            # (K, H, W, D)
        X_k_2d = anchor_feat_k.reshape(-1, D)
        R = procrustes_orthogonal(X_k_2d, X_ref_2d)
        residual = float(np.linalg.norm(X_k_2d @ R - X_ref_2d, axis=1).mean())
        Rs.append(R)
        residuals.append(residual)
        logger.info(f"  chunk {ci} → chunk_0 Procrustes residual: {residual:.4f}")

    # Step 5: build unified [N, H, W, D]
    unified = np.zeros((N, H, W, D), dtype=np.float32)
    written = np.zeros(N, dtype=bool)

    # 5a. anchor frames take chunk_0's value (the reference; no rotation)
    for local_a, global_a in enumerate(anchor_indices):
        unified[global_a] = chunk_feats[0][local_a]
        written[global_a] = True

    # 5b. non-anchor frames take their own chunk's aligned value
    for ci, chunk in enumerate(chunks):
        feat = chunk_feats[ci]
        R = Rs[ci]
        for local_i, global_i in zip(chunk["new_local"], chunk["global_idx"][K:]):
            if written[global_i]:
                continue                                                # safety
            f2d = feat[local_i].reshape(-1, D) @ R                     # rotate
            f2d = f2d / (np.linalg.norm(f2d, axis=1, keepdims=True) + 1e-8)
            unified[global_i] = f2d.reshape(H, W, D)
            written[global_i] = True

    if not written.all():
        missing = np.where(~written)[0].tolist()
        logger.warning(f"compute_unified_part_feat: {len(missing)} frames "
                       f"have no feature filled (indices: {missing[:10]}...).")

    diag = {
        "anchor_indices_global": anchor_indices,
        "qualities":             qualities.tolist(),
        "num_chunks":            num_chunks,
        "chunk_sizes":           [len(c["global_idx"]) for c in chunks],
        "procrustes_residuals":  residuals,
        "feature_dim":           D,
        "image_hw":              [H, W],
        "K_anchor":              K,
    }
    if not return_diagnostics:
        diag = {}
    return unified, diag


def compute_unified_part_feat_mask_aligned(
    model,
    rgb_paths: List[str],
    poses_c2w: np.ndarray,
    anchor_masks: Dict[int, List[np.ndarray]],
    chunk_size: int,
    anchor_indices_override: Optional[List[int]] = None,
    K_anchor: int = 10,
    image_size: Tuple[int, int] = (504, 336),
    device: str = "cuda",
    pose_alpha: float = 1.0,
    pose_beta: float = 0.5,
    quality_trim_pct: float = 30.0,
    min_mask_pairs: int = 8,
    return_diagnostics: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """
    v7_9 alignment: estimate each chunk's Procrustes R from anchor mask-pooled
    IGGT features instead of all anchor pixels.

    Anchor masks are computed once per anchor frame before IGGT alignment.
    The same masks are pooled on chunk_0 and chunk_k anchor features, producing
    object/region-level correspondence pairs. If too few valid mask pairs exist,
    this falls back to all-pixel Procrustes for that chunk.
    """
    N = len(rgb_paths)
    H, W = image_size[1], image_size[0]

    if anchor_indices_override is None:
        anchor_indices, qualities = select_anchors(
            rgb_paths, poses_c2w, K=K_anchor,
            alpha=pose_alpha, beta=pose_beta,
            quality_trim_pct=quality_trim_pct,
        )
    else:
        anchor_indices = sorted(int(i) for i in anchor_indices_override)
        qualities = np.array(
            [_laplacian_var(p) for p in rgb_paths], dtype=np.float32,
        )
    K = len(anchor_indices)
    if K == 0:
        raise RuntimeError("no anchor frames could be selected")
    logger.info(f"v7_9 anchors selected (global indices): {anchor_indices}")

    chunks = build_chunks(N, anchor_indices, chunk_size, K)
    num_chunks = len(chunks)
    logger.info(
        f"v7_9 chunks built: {num_chunks} chunks of size "
        f"{[len(c['global_idx']) for c in chunks]}"
    )

    chunk_feats: List[np.ndarray] = []
    for ci, chunk in enumerate(chunks):
        local_paths = [rgb_paths[i] for i in chunk["global_idx"]]
        logger.info(f"  IGGT forward chunk {ci+1}/{num_chunks} "
                    f"(size {len(local_paths)})...")
        feat = _forward_iggt_chunk(model, local_paths, image_size, device)
        chunk_feats.append(feat)
        torch.cuda.empty_cache()

    D = chunk_feats[0].shape[-1]
    anchor_feat_ref = chunk_feats[0][:K]
    X_ref_pixel = anchor_feat_ref.reshape(-1, D)
    X_ref_mask = _pool_anchor_mask_features(
        chunk_feats[0], anchor_masks, anchor_indices,
    )

    Rs: List[np.ndarray] = [np.eye(D, dtype=np.float32)]
    residuals: List[float] = [0.0]
    mask_residuals: List[float] = [0.0]
    mask_pair_counts: List[int] = [int(len(X_ref_mask))]
    align_modes: List[str] = ["reference"]

    for ci in range(1, num_chunks):
        anchor_feat_k = chunk_feats[ci][:K]
        X_k_mask = _pool_anchor_mask_features(
            chunk_feats[ci], anchor_masks, anchor_indices,
        )
        use_mask = (
            len(X_ref_mask) >= min_mask_pairs
            and len(X_k_mask) == len(X_ref_mask)
        )
        if use_mask:
            R = procrustes_orthogonal(X_k_mask, X_ref_mask)
            mask_res = float(np.linalg.norm(
                X_k_mask @ R - X_ref_mask, axis=1,
            ).mean())
            align_modes.append("mask_pooled")
        else:
            X_k_pixel = anchor_feat_k.reshape(-1, D)
            R = procrustes_orthogonal(X_k_pixel, X_ref_pixel)
            mask_res = float("nan")
            align_modes.append("pixel_fallback")

        X_k_pixel = anchor_feat_k.reshape(-1, D)
        pixel_res = float(np.linalg.norm(
            X_k_pixel @ R - X_ref_pixel, axis=1,
        ).mean())
        Rs.append(R)
        residuals.append(pixel_res)
        mask_residuals.append(mask_res)
        mask_pair_counts.append(int(len(X_k_mask)))
        logger.info(
            f"  chunk {ci} → chunk_0 v7_9 {align_modes[-1]} "
            f"pixel_res={pixel_res:.4f} mask_res={mask_res:.4f} "
            f"pairs={len(X_k_mask)}"
        )

    unified = np.zeros((N, H, W, D), dtype=np.float32)
    written = np.zeros(N, dtype=bool)

    for local_a, global_a in enumerate(anchor_indices):
        unified[global_a] = chunk_feats[0][local_a]
        written[global_a] = True

    for ci, chunk in enumerate(chunks):
        feat = chunk_feats[ci]
        R = Rs[ci]
        for local_i, global_i in zip(chunk["new_local"], chunk["global_idx"][K:]):
            if written[global_i]:
                continue
            f2d = feat[local_i].reshape(-1, D) @ R
            f2d = f2d / (np.linalg.norm(f2d, axis=1, keepdims=True) + 1e-8)
            unified[global_i] = f2d.reshape(H, W, D)
            written[global_i] = True

    if not written.all():
        missing = np.where(~written)[0].tolist()
        logger.warning(f"compute_unified_part_feat_mask_aligned: "
                       f"{len(missing)} frames have no feature filled "
                       f"(indices: {missing[:10]}...).")

    diag = {
        "alignment_version":      "v7_9_mask_pooled_procrustes",
        "anchor_indices_global": anchor_indices,
        "qualities":             qualities.tolist(),
        "num_chunks":            num_chunks,
        "chunk_sizes":           [len(c["global_idx"]) for c in chunks],
        "procrustes_residuals":  residuals,
        "mask_residuals":        mask_residuals,
        "mask_pair_counts":      mask_pair_counts,
        "align_modes":           align_modes,
        "feature_dim":           D,
        "image_hw":              [H, W],
        "K_anchor":              K,
    }
    if not return_diagnostics:
        diag = {}
    return unified, diag


# ═════════════════════════════════════════════════════════════════════════════
# KV-cache-based alignment-free path (Procrustes 단계 제거)
# ═════════════════════════════════════════════════════════════════════════════
#
# 동기:
#   기존 compute_unified_part_feat() 는 chunk 마다 IGGT inference → Procrustes 로
#   anchor feature 정렬. 하지만 IGGT 의 attention 이 batch context 의존이라
#   anchor 자체의 feature 가 chunk 마다 살짝 달라짐 → Procrustes 는 1개의 global
#   linear 변환으로 보정 시도하지만 본질적 non-linear drift 는 잡지 못함
#   (mask-weighted Procrustes 도 동일 한계).
#
# 해결:
#   anchor 만 1회 IGGT 추론 + 각 global block 입력 시점의 anchor token 캐시.
#   각 chunk 추론 시 cached anchor token 을 prefix 로 결합 → anchor 토큰의
#   hidden state 가 chunk 간 deterministic → drift 본질적 제거.
#   Procrustes 단계 불필요.
#
# 추가:
#   anchor 선정도 pose FPS 가 아닌 frame-overlap 기반으로 (인접 anchor 끼리
#   target overlap 25% 정도) — coverage 자동 조정.
# ═════════════════════════════════════════════════════════════════════════════


def _project_to_frame(
    pts_world: np.ndarray,        # (N, 3)
    intrinsic: np.ndarray,        # (3, 3)
    pose_c2w_target: np.ndarray,  # (4, 4)
) -> Tuple[np.ndarray, np.ndarray]:
    """world points → target frame uv + depth."""
    R = pose_c2w_target[:3, :3]
    t = pose_c2w_target[:3, 3]
    R_inv = R.T
    t_inv = -R_inv @ t
    pts_cam = pts_world @ R_inv.T + t_inv               # (N, 3)
    z = pts_cam[:, 2]
    valid_z = z > 1e-6
    uv_h = pts_cam @ intrinsic.T                        # (N, 3)
    uv = np.zeros((len(pts_world), 2), dtype=np.float32)
    uv[valid_z] = uv_h[valid_z, :2] / z[valid_z, None]
    return uv, z


def compute_frame_overlap(
    depth_i: np.ndarray,           # (H, W)
    pose_i: np.ndarray,            # (4, 4) c2w
    pose_j: np.ndarray,            # (4, 4) c2w
    intrinsic: np.ndarray,         # (3, 3)
    sample_stride: int = 8,        # 모든 픽셀이 아니라 stride 로 샘플링 (속도)
) -> float:
    """frame_i 의 valid pixel 중 frame_j 의 frustum 안에 들어가는 비율."""
    H, W = depth_i.shape
    ys = np.arange(0, H, sample_stride)
    xs = np.arange(0, W, sample_stride)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    uv = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
    depth_sample = depth_i[yy, xx].ravel()
    valid = (depth_sample > 0) & np.isfinite(depth_sample)
    if valid.sum() == 0:
        return 0.0
    uv = uv[valid]
    z = depth_sample[valid]

    # unproject (i frame) → world
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    x_cam = (uv[:, 0] - cx) * z / fx
    y_cam = (uv[:, 1] - cy) * z / fy
    pts_cam_i = np.stack([x_cam, y_cam, z], axis=1)
    R_i = pose_i[:3, :3]
    t_i = pose_i[:3, 3]
    pts_world = pts_cam_i @ R_i.T + t_i

    # project into frame j
    uv_j, z_j = _project_to_frame(pts_world, intrinsic, pose_j)
    in_view = (
        (uv_j[:, 0] >= 0) & (uv_j[:, 0] < W) &
        (uv_j[:, 1] >= 0) & (uv_j[:, 1] < H) &
        (z_j > 0)
    )
    return float(in_view.sum()) / float(len(uv))


def select_anchors_by_overlap(
    rgb_paths: List[str],
    depths: np.ndarray,            # (N, H, W) — GT or predicted depth
    poses_c2w: np.ndarray,         # (N, 4, 4)
    intrinsic: np.ndarray,         # (3, 3)
    target_overlap: float = 0.25,
    min_k: int = 5,
    max_k: int = 30,
    sample_stride: int = 8,
) -> Tuple[List[int], List[float]]:
    """
    인접 anchor 간 view frustum overlap ≈ target_overlap 으로 greedy sampling.

    Returns
    -------
    anchor_indices : sorted list[int]
    overlaps       : list of overlap ratio (선정된 인접 쌍의 overlap)
    """
    N = len(rgb_paths)
    if N == 0:
        return [], []
    anchors = [0]
    overlaps: List[float] = []
    for i in range(1, N):
        ov = compute_frame_overlap(
            depths[i], poses_c2w[i], poses_c2w[anchors[-1]], intrinsic, sample_stride,
        )
        if ov <= target_overlap:
            anchors.append(i)
            overlaps.append(ov)
            if len(anchors) >= max_k:
                break

    # 너무 적으면 균등 분포 fallback
    if len(anchors) < min_k:
        logger.warning(
            f"select_anchors_by_overlap: only {len(anchors)} anchors found "
            f"(target {target_overlap}). Falling back to uniform spacing K={min_k}."
        )
        step = max(1, N // min_k)
        anchors = list(range(0, N, step))[:min_k]
        overlaps = []
    logger.info(
        f"select_anchors_by_overlap: {len(anchors)} anchors selected "
        f"(target_overlap={target_overlap})"
    )
    return sorted(anchors), overlaps


def _build_chunks_no_anchor(
    N: int,
    anchor_indices: List[int],
    chunk_size: int,
) -> List[Dict]:
    """
    KV-cache 모드용 chunk 분할 — chunk 안에 anchor 미포함 (anchor 는 별도 pre-pass).

    Returns list of dicts: { "global_idx": [...] } — non-anchor frame indices only.
    """
    non_anchor = [i for i in range(N) if i not in anchor_indices]
    chunks: List[Dict] = []
    for ci in range(0, len(non_anchor), chunk_size):
        chunks.append({
            "global_idx": non_anchor[ci:ci + chunk_size],
        })
    return chunks


def _build_chunks_all_frames(N: int, chunk_size: int) -> List[Dict]:
    """
    Anchor-in-chunk 모드용 chunk 분할 — 모든 frame 을 자연 순서로 균등 분할.
    anchor frames 도 자기 frame index 의 chunk 에 자연스럽게 포함됨.

    Returns list of dicts: { "global_idx": [...] }
    """
    chunks: List[Dict] = []
    for ci in range(0, N, chunk_size):
        chunks.append({
            "global_idx": list(range(ci, min(ci + chunk_size, N))),
        })
    return chunks


def _forward_iggt_anchor_cache(
    model,
    anchor_paths: List[str],
    image_size: Tuple[int, int],
    device: str,
) -> Tuple[np.ndarray, list]:
    """
    Anchor 만 IGGT 추론 → (anchor_part_feat (K, H, W, D), anchor_cache).
    anchor_part_feat 은 L2-normalize 된 numpy float32.
    """
    from iggt.utils.load_fn import load_and_preprocess_images

    images = load_and_preprocess_images(
        anchor_paths, mode="resize", resize_target_size=image_size,
    ).to(device)
    dtype = (torch.bfloat16
             if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
             else torch.float16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        with torch.nn.attention.sdpa_kernel([
            torch.nn.attention.SDPBackend.FLASH_ATTENTION,
            torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
            torch.nn.attention.SDPBackend.MATH,
        ]):
            data = model.precompute_anchor_cache(images)

    anchor_cache = data["anchor_cache"]
    pf = data["part_feat"]
    if pf.dim() == 5:
        pf = pf.squeeze(0)
    pf = pf.permute(0, 2, 3, 1).float().cpu()
    pf = F.normalize(pf, dim=3)
    return pf.numpy(), anchor_cache


def _forward_iggt_chunk_with_anchor(
    model,
    chunk_paths: List[str],
    anchor_cache: list,
    image_size: Tuple[int, int],
    device: str,
) -> np.ndarray:
    """Chunk (anchor 미포함) IGGT 추론 with anchor prefix → (S, H, W, D)."""
    from iggt.utils.load_fn import load_and_preprocess_images

    images = load_and_preprocess_images(
        chunk_paths, mode="resize", resize_target_size=image_size,
    ).to(device)
    dtype = (torch.bfloat16
             if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
             else torch.float16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        with torch.nn.attention.sdpa_kernel([
            torch.nn.attention.SDPBackend.FLASH_ATTENTION,
            torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
            torch.nn.attention.SDPBackend.MATH,
        ]):
            pf = model.infer_chunk_with_anchors(images, anchor_cache)

    if pf.dim() == 5:
        pf = pf.squeeze(0)
    pf = pf.permute(0, 2, 3, 1).float().cpu()
    pf = F.normalize(pf, dim=3)
    return pf.numpy()


def compute_unified_part_feat_kv_cached(
    model,
    rgb_paths: List[str],
    depths: np.ndarray,            # (N, H, W) — overlap mode 에서만 사용 (FPS 모드는 무시)
    poses_c2w: np.ndarray,         # (N, 4, 4)
    intrinsic: np.ndarray,         # (3, 3) — overlap mode 에서만 사용
    chunk_size: int = 40,          # chunk 당 NEW frame 수 (anchor 는 별도 prefix)
    selection_mode: str = "pose_fps",  # "pose_fps" (검증된) | "overlap" (실험적)
    anchor_k: int = 20,             # FPS 모드의 K (보수적 default)
    fps_alpha: float = 1.0,         # FPS pose distance 의 translation 가중
    fps_beta: float = 0.5,          # FPS pose distance 의 rotation 가중
    fps_quality_trim: float = 30.0, # FPS 의 Laplacian quality filter (하위 N%)
    target_overlap: float = 0.4,    # overlap 모드 전용
    min_k: int = 10,                # overlap 모드 전용
    max_k: int = 30,                # overlap 모드 전용
    image_size: Tuple[int, int] = (504, 336),
    device: str = "cuda",
    anchor_in_chunks: bool = False, # ★ NEW: True 면 anchor 도 자기 frame 위치 chunk 에 포함
    return_diagnostics: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """
    Procrustes-free unified part_feat — KV cache 식 anchor prefix 추론.

    Pipeline:
      1. anchor 선정 (selection_mode 에 따라 FPS or overlap)
      2. anchor 만 1회 IGGT → anchor_cache (+ anchor part_feat)
      3. chunks 빌드:
         - anchor_in_chunks=False (default): non-anchor frames 만 chunks
         - anchor_in_chunks=True: 모든 frame 자연 순서 chunks (anchor 자기 위치 포함)
      4. 각 chunk: infer_chunk_with_anchors → part_feat
      5. unified[N, H, W, D] 조립:
         - anchor_in_chunks=False: anchor 는 step 2 결과, non-anchor 는 step 4 결과
         - anchor_in_chunks=True: 모든 frame 이 step 4 결과 (같은 inference path)
                                   → anchor↔non-anchor 일관성 보장
                                   → 단 anchor 가 attention 에 두 번 (cache prefix + chunk batch)

    Returns
    -------
    unified : (N, H, W, D) float32 — 모든 frame 이 동일한 reference space
    diag    : dict (anchor_indices, overlaps, num_chunks, ...)
    """
    N = len(rgb_paths)
    H, W = image_size[1], image_size[0]

    # Step 1: anchor selection (mode dispatch)
    if selection_mode == "pose_fps":
        # 검증된 표준 방법 — FPS on (translation + rotation) + Laplacian quality filter
        anchor_indices, _qualities = select_anchors(
            rgb_paths, poses_c2w, K=anchor_k,
            alpha=fps_alpha, beta=fps_beta,
            quality_trim_pct=fps_quality_trim,
        )
        overlaps = []   # FPS 모드는 overlap 정보 없음
        logger.info(f"  KV-cache anchors (FPS): K={len(anchor_indices)} from {N} frames")
    elif selection_mode == "overlap":
        # 실험적 — frustum overlap 기반 greedy
        anchor_indices, overlaps = select_anchors_by_overlap(
            rgb_paths, depths, poses_c2w, intrinsic,
            target_overlap=target_overlap, min_k=min_k, max_k=max_k,
        )
        logger.info(f"  KV-cache anchors (overlap): K={len(anchor_indices)} target={target_overlap}")
    else:
        raise ValueError(f"Unknown selection_mode: {selection_mode!r}. Use 'pose_fps' or 'overlap'.")

    K = len(anchor_indices)
    if K == 0:
        raise RuntimeError("no anchor frames could be selected")

    # ─── Validation log: anchor selection ───
    logger.info("=" * 72)
    logger.info(f"[KV-cache] Anchor selection ({selection_mode})")
    logger.info(f"  K={K} from {N} frames  (requested K={anchor_k if selection_mode == 'pose_fps' else 'auto'})")
    if K <= 30:
        logger.info(f"  anchor indices (global): {anchor_indices}")
    else:
        logger.info(f"  anchor indices (global) [first 20]: {anchor_indices[:20]}...")
    if selection_mode == "overlap" and overlaps:
        logger.info(f"  adjacent overlaps: min={min(overlaps):.3f}, "
                    f"max={max(overlaps):.3f}, mean={float(np.mean(overlaps)):.3f}")

    # Step 2: anchor-only IGGT → cache + anchor's part_feat
    logger.info(f"[KV-cache] Anchor pre-pass: IGGT inference on {K} anchor frames...")
    anchor_paths = [rgb_paths[i] for i in anchor_indices]
    anchor_pf, anchor_cache = _forward_iggt_anchor_cache(
        model, anchor_paths, image_size, device,
    )
    torch.cuda.empty_cache()
    D = anchor_pf.shape[-1]

    # ─── Validation log: anchor pre-pass ───
    cache_layers = len(anchor_cache)
    cache_bytes = sum(c.element_size() * c.nelement() for c in anchor_cache)
    cache_dtype = str(anchor_cache[0].dtype) if cache_layers > 0 else "n/a"
    cache_shape = tuple(anchor_cache[0].shape) if cache_layers > 0 else ()
    anchor_norms = np.linalg.norm(anchor_pf, axis=-1)   # (K, H, W)
    logger.info(f"[KV-cache] Anchor cache built:")
    logger.info(f"  cache layers: {cache_layers}, per-layer shape: {cache_shape}, dtype: {cache_dtype}")
    logger.info(f"  cache total: {cache_bytes/1e6:.1f} MB")
    logger.info(f"  anchor part_feat shape: {anchor_pf.shape}, dtype: {anchor_pf.dtype}")
    logger.info(f"  anchor feat L2-norm (should ≈ 1.0): "
                f"mean={float(anchor_norms.mean()):.4f}, "
                f"std={float(anchor_norms.std()):.6f}")
    logger.info(f"  anchor feat value range: "
                f"[{float(anchor_pf.min()):.3f}, {float(anchor_pf.max()):.3f}]")

    # Step 3: chunk inference with anchor prefix
    if anchor_in_chunks:
        # anchor 도 자기 frame index 의 chunk 에 자연 포함 — 모든 frame 이 chunk path
        chunks = _build_chunks_all_frames(N, chunk_size)
        chunk_mode_label = "all-frames (anchor in natural chunks)"
    else:
        # 기존 default — anchor 는 chunk 에서 제외
        chunks = _build_chunks_no_anchor(N, anchor_indices, chunk_size)
        chunk_mode_label = "non-anchor only"
    num_chunks = len(chunks)
    logger.info(f"[KV-cache] Chunk plan ({chunk_mode_label}): {num_chunks} chunks of size "
                f"{[len(c['global_idx']) for c in chunks]}")

    # Step 4: assemble unified + 검증 로그
    unified = np.zeros((N, H, W, D), dtype=np.float32)
    written = np.zeros(N, dtype=bool)
    if not anchor_in_chunks:
        # 기본 모드: anchor 는 anchor pre-pass 결과 사용
        for k_local, k_global in enumerate(anchor_indices):
            unified[k_global] = anchor_pf[k_local]
            written[k_global] = True
    # anchor_in_chunks=True 인 경우 anchor 도 chunk inference 결과를 받아야 하므로
    # unified 에 미리 채우지 않음 (chunk loop 에서 채워짐)

    chunk_stats: List[Dict] = []
    for ci, chunk in enumerate(chunks):
        if len(chunk["global_idx"]) == 0:
            continue
        chunk_paths = [rgb_paths[i] for i in chunk["global_idx"]]
        logger.info(f"[KV-cache] chunk {ci+1}/{num_chunks}: inferencing {len(chunk_paths)} frames "
                    f"(anchor prefix K={K} via cache)...")
        chunk_pf = _forward_iggt_chunk_with_anchor(
            model, chunk_paths, anchor_cache, image_size, device,
        )
        # ─── Validation log: chunk inference ───
        cn = np.linalg.norm(chunk_pf, axis=-1)
        cs = {
            "chunk_idx":    ci,
            "n_frames":     len(chunk_paths),
            "shape":        chunk_pf.shape,
            "norm_mean":    float(cn.mean()),
            "norm_std":     float(cn.std()),
            "val_min":      float(chunk_pf.min()),
            "val_max":      float(chunk_pf.max()),
            "first_frame":  chunk["global_idx"][0],
            "last_frame":   chunk["global_idx"][-1],
        }
        chunk_stats.append(cs)
        logger.info(f"  → chunk {ci+1} part_feat: shape={cs['shape']}, "
                    f"L2-norm mean={cs['norm_mean']:.4f} (std={cs['norm_std']:.6f}), "
                    f"value range=[{cs['val_min']:.3f}, {cs['val_max']:.3f}]")
        for li, gi in enumerate(chunk["global_idx"]):
            unified[gi] = chunk_pf[li]
            written[gi] = True
        torch.cuda.empty_cache()

    # ─── Validation log: 최종 unified consistency ───
    logger.info(f"[KV-cache] Assembly complete:")
    logger.info(f"  unified shape: {unified.shape}, dtype: {unified.dtype}")
    logger.info(f"  filled: {int(written.sum())}/{N} frames "
                f"({'OK' if written.all() else 'MISSING ' + str(N - int(written.sum()))})")

    # Anchor consistency 검증 — 모드별 다른 의미
    anchor_diff_max = 0.0
    anchor_chunk_pre_pass_cos_mean = None
    if not anchor_in_chunks:
        # 기본 모드: unified[anchor] 가 anchor_pf 와 정확히 일치해야 함 (복사)
        for k_local, k_global in enumerate(anchor_indices):
            d = float(np.abs(unified[k_global] - anchor_pf[k_local]).max())
            if d > anchor_diff_max:
                anchor_diff_max = d
        logger.info(f"  anchor consistency (unified[anchor] vs anchor_pf): "
                    f"max abs diff = {anchor_diff_max:.6e}  "
                    f"({'OK (=0)' if anchor_diff_max == 0.0 else 'WARN'})")
    else:
        # anchor_in_chunks 모드:
        # unified[anchor] 는 chunk inference 결과 (anchor pre-pass 결과 아님).
        # anchor pre-pass 결과 (anchor_pf) 와의 cosine 비교 → 두 inference path 차이 측정
        cos_list = []
        for k_local, k_global in enumerate(anchor_indices):
            a_pre = anchor_pf[k_local].reshape(-1, D)            # (H*W, D)
            a_chk = unified[k_global].reshape(-1, D)
            a_pre_n = a_pre / (np.linalg.norm(a_pre, axis=-1, keepdims=True) + 1e-8)
            a_chk_n = a_chk / (np.linalg.norm(a_chk, axis=-1, keepdims=True) + 1e-8)
            c = (a_pre_n * a_chk_n).sum(axis=-1)
            cos_list.append(float(c.mean()))
            d = float(np.abs(a_pre - a_chk).max())
            if d > anchor_diff_max:
                anchor_diff_max = d
        anchor_chunk_pre_pass_cos_mean = float(np.mean(cos_list))
        logger.info(f"  anchor path comparison (pre-pass anchor-only vs chunk inference):")
        logger.info(f"    pixel-wise cos mean over {K} anchors: {anchor_chunk_pre_pass_cos_mean:.6f}")
        logger.info(f"    max abs diff: {anchor_diff_max:.6e}")
        logger.info(f"    → 1.0 가까울수록 두 path 가 비슷 (anchor↔non-anchor 일관성 ↑)")

    # Cross-frame norm uniformity (모든 frame 의 feature 가 unit-norm 인가)
    all_norms = np.linalg.norm(unified[written], axis=-1)
    logger.info(f"  unified L2-norm across {int(written.sum())} frames: "
                f"mean={float(all_norms.mean()):.4f}, "
                f"std={float(all_norms.std()):.6f}, "
                f"min={float(all_norms.min()):.4f}, max={float(all_norms.max()):.4f}")
    logger.info("=" * 72)

    if not written.all():
        missing = np.where(~written)[0].tolist()
        logger.warning(f"compute_unified_part_feat_kv_cached: {len(missing)} frames "
                       f"have no feature filled (indices: {missing[:10]}...)")

    diag = {
        "anchor_indices_global": anchor_indices,
        "selection_mode":        selection_mode,
        "anchor_in_chunks":      bool(anchor_in_chunks),
        "overlaps":              overlaps,
        "target_overlap":        target_overlap if selection_mode == "overlap" else None,
        "anchor_k_requested":    anchor_k if selection_mode == "pose_fps" else None,
        "num_chunks":            num_chunks,
        "chunk_sizes":           [len(c["global_idx"]) for c in chunks],
        "feature_dim":           D,
        "image_hw":              [H, W],
        "K_anchor":              K,
        "method":                "kv_cached_anchor_in_chunks" if anchor_in_chunks else "kv_cached_no_procrustes",
        # 검증용 stats
        "anchor_norm_mean":      float(np.linalg.norm(anchor_pf, axis=-1).mean()),
        "anchor_norm_std":       float(np.linalg.norm(anchor_pf, axis=-1).std()),
        "anchor_consistency_max_diff": float(anchor_diff_max),
        "anchor_chunk_pre_pass_cos_mean": anchor_chunk_pre_pass_cos_mean,
        "unified_norm_mean":     float(all_norms.mean()),
        "unified_norm_std":      float(all_norms.std()),
        "anchor_cache_layers":   cache_layers,
        "anchor_cache_mb":       float(cache_bytes / 1e6),
        "chunk_stats":           [
            {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items()}
            for s in chunk_stats
        ],
    }
    if not return_diagnostics:
        diag = {}
    return unified, diag


# ═════════════════════════════════════════════════════════════════════════════
# Unaligned chunked IGGT inference (no Procrustes, no KV cache, no anchor)
# ═════════════════════════════════════════════════════════════════════════════
#
# 동기:
#   IGGT alignment 자체를 폐기. chunk 별로 독립 IGGT inference 만 수행.
#   - Within chunk: 같은 batch 라 features 일관 → instance 매칭 가능
#   - Cross chunks: 다른 batch context 라 reference 다름 → visual sim 사용 안 함
#                    cross-chunk merge 는 spatial overlap 만으로 동작
#
#   v7_8_spatialoverlap.py 의 Phase 3 에서 사용.
# ═════════════════════════════════════════════════════════════════════════════


def compute_chunked_part_feat_unaligned(
    model,
    rgb_paths: List[str],
    chunk_size: int = 50,
    image_size: Tuple[int, int] = (504, 336),
    device: str = "cuda",
    return_diagnostics: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """
    Alignment 없이 chunk 별 독립 IGGT inference. 각 chunk 가 자기 reference space.

    Pipeline:
      1. 입력 frames 를 chunk_size 단위로 균등 분할 (e.g., [0..49], [50..99], ...)
      2. 각 chunk 별 IGGT 1회 추론 → part_feat (S_i, H, W, D)
      3. unified[start:end] = chunk_pf  (segment 별로 독립 reference)

    주의:
      - unified[i] 와 unified[j] 가 다른 chunk 에 속하면 IGGT feature 의 reference 가 다름
      - within-chunk matching: cosine 의미 있음
      - cross-chunk matching: cosine 의미 없음 → spatial overlap 만 사용해야 함

    Returns
    -------
    unified : (N, H, W, D) float32 — 각 chunk segment 가 독립 reference
    diag    : dict — { "method": "chunked_unaligned", chunk_sizes, K_anchor=0, ... }
    """
    N = len(rgb_paths)
    H, W = image_size[1], image_size[0]
    if N == 0:
        raise RuntimeError("rgb_paths is empty")

    # Step 1: chunk 분할 (균등, 자연 순서)
    chunks = [(i, min(i + chunk_size, N)) for i in range(0, N, chunk_size)]
    num_chunks = len(chunks)

    logger.info("=" * 72)
    logger.info(f"[Unaligned] chunk-별 독립 IGGT inference (no alignment)")
    logger.info(f"  N={N}, chunk_size={chunk_size}, num_chunks={num_chunks}")
    logger.info(f"  chunk ranges: {[(s, e) for s, e in chunks]}")

    # Step 2: 각 chunk 독립 inference
    unified: Optional[np.ndarray] = None
    chunk_stats: List[Dict] = []

    for ci, (start, end) in enumerate(chunks):
        chunk_paths = rgb_paths[start:end]
        logger.info(f"[Unaligned] chunk {ci+1}/{num_chunks}: "
                    f"frames [{start}..{end-1}] ({len(chunk_paths)} frames) IGGT inference...")
        chunk_pf = _forward_iggt_chunk(model, chunk_paths, image_size, device)
        # chunk_pf shape: (S_i, H, W, D)
        if unified is None:
            D = chunk_pf.shape[-1]
            unified = np.zeros((N, H, W, D), dtype=np.float32)
        unified[start:end] = chunk_pf

        # stats
        cn = np.linalg.norm(chunk_pf, axis=-1)
        cs = {
            "chunk_idx":   ci,
            "n_frames":    len(chunk_paths),
            "frame_range": (start, end - 1),
            "shape":       chunk_pf.shape,
            "norm_mean":   float(cn.mean()),
            "norm_std":    float(cn.std()),
            "val_min":     float(chunk_pf.min()),
            "val_max":     float(chunk_pf.max()),
        }
        chunk_stats.append(cs)
        logger.info(f"  → chunk {ci+1} part_feat: shape={cs['shape']}, "
                    f"L2-norm mean={cs['norm_mean']:.4f} (std={cs['norm_std']:.6f}), "
                    f"value range=[{cs['val_min']:.3f}, {cs['val_max']:.3f}]")
        torch.cuda.empty_cache()

    # 검증 로그
    all_norms = np.linalg.norm(unified, axis=-1)
    logger.info(f"[Unaligned] Assembly complete:")
    logger.info(f"  unified shape: {unified.shape}, dtype: {unified.dtype}")
    logger.info(f"  unified L2-norm: mean={float(all_norms.mean()):.4f}, "
                f"std={float(all_norms.std()):.6f}, "
                f"min={float(all_norms.min()):.4f}, max={float(all_norms.max()):.4f}")
    logger.info(f"  ★ NOTE: 각 chunk segment 가 독립 reference. "
                f"cross-chunk visual sim 의미 없음 — spatial overlap 사용 권장")
    logger.info("=" * 72)

    diag = {
        "method":             "chunked_unaligned",
        "num_chunks":         num_chunks,
        "chunk_sizes":        [e - s for s, e in chunks],
        "chunk_ranges":       [list(r) for r in chunks],
        "feature_dim":        unified.shape[-1] if unified is not None else None,
        "image_hw":           [H, W],
        "K_anchor":           0,
        "anchor_indices_global": [],
        # alignment 미수행 표시
        "alignment_done":     False,
        "unified_norm_mean":  float(all_norms.mean()),
        "unified_norm_std":   float(all_norms.std()),
        "chunk_stats":        [
            {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items()}
            for s in chunk_stats
        ],
    }
    if not return_diagnostics:
        diag = {}
    return unified, diag
