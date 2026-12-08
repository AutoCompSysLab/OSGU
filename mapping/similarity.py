"""
mapping/similarity.py
=====================
유사도 계산 + AND 조건 매칭.
- spatial similarity  : point cloud proximity overlap (cKDTree)
- visual similarity   : IGGT feature cosine similarity
- match               : spatial AND visual 둘 다 threshold 초과해야 매칭
"""

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


# ── Spatial Similarity (Point Cloud Overlap) ─────────────────────────────────

def compute_spatial_sim(
    detections: List[Dict],
    objects: List[Dict],
    voxel_size: float = 0.025,
) -> torch.Tensor:
    """
    Detection ↔ Object 간 point cloud proximity overlap 행렬.

    각 detection의 포인트에서 object의 최근접 포인트까지 거리를 구하고,
    voxel_size 이내인 포인트 비율을 overlap으로 반환.

    Parameters
    ----------
    detections : M개 detection dicts (각각 "pcd" 키 필요)
    objects    : N개 object dicts (각각 "pcd" 키 필요)
    voxel_size : 근접 판정 거리 기준

    Returns
    -------
    (M, N) torch.Tensor — overlap ratio in [0, 1]
    """
    M, N = len(detections), len(objects)
    sim = torch.zeros(M, N)

    # object별 KDTree 미리 구축
    obj_trees = []
    for obj in objects:
        pts = np.asarray(obj["pcd"].points)
        obj_trees.append(cKDTree(pts) if len(pts) > 0 else None)

    for i, det in enumerate(detections):
        det_pts = np.asarray(det["pcd"].points)
        if len(det_pts) == 0:
            continue
        for j in range(N):
            if obj_trees[j] is None:
                continue
            dists, _ = obj_trees[j].query(det_pts)
            close_count = int((dists < voxel_size).sum())
            sim[i, j] = close_count / len(det_pts)

    return sim


# ── Visual Similarity ─────────────────────────────────────────────────────────

def compute_visual_sim(
    detections: List[Dict],
    objects: List[Dict],
) -> torch.Tensor:
    """
    Detection ↔ Object 간 IGGT feature cosine similarity 행렬.

    Returns
    -------
    (M, N) torch.Tensor — cosine similarity in [-1, 1]
    """
    det_fts = torch.stack([d["iggt_ft"] for d in detections])  # (M, D)
    obj_fts = torch.stack([o["iggt_ft"] for o in objects])     # (N, D)

    # (M, D, 1) vs (1, D, N) → cosine sim along dim=1 → (M, N)
    sim = F.cosine_similarity(
        det_fts.unsqueeze(2),
        obj_fts.T.unsqueeze(0),
        dim=1,
    )
    return sim


# ── Matching (AND 조건) ──────────────────────────────────────────────────────

def match(
    spatial_sim: torch.Tensor,
    visual_sim: torch.Tensor,
    spatial_thresh: float = 0.1,
    visual_thresh: float = 0.75,
) -> List[Optional[int]]:
    """
    AND 조건 매칭: spatial AND visual 둘 다 threshold 초과해야 매칭.

    1. spatial_sim > spatial_thresh 인 후보만 남김
    2. 남은 후보 중 visual_sim이 가장 높은 object 선택
    3. 그 visual_sim > visual_thresh 이면 매칭, 아니면 새 객체

    Parameters
    ----------
    spatial_sim    : (M, N) point cloud overlap ratio
    visual_sim     : (M, N) IGGT feature cosine similarity
    spatial_thresh : overlap 최소 조건
    visual_thresh  : visual 최소 조건

    Returns
    -------
    List of length M.
    match[i] = j    → detection i matched to object j
    match[i] = None → unmatched (새 객체)
    """
    M, N = spatial_sim.shape
    matches: List[Optional[int]] = []

    for i in range(M):
        # spatial threshold를 만족하는 후보만
        spatial_mask = spatial_sim[i] > spatial_thresh  # (N,)

        if not spatial_mask.any():
            matches.append(None)
            continue

        # 후보 중 visual sim이 가장 높은 것
        masked_visual = visual_sim[i].clone()
        masked_visual[~spatial_mask] = -float("inf")

        max_vis, max_idx = masked_visual.max(dim=0)

        if max_vis.item() > visual_thresh:
            matches.append(int(max_idx.item()))
        else:
            matches.append(None)

    return matches
