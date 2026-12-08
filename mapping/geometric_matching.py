"""
mapping/geometric_matching.py
=============================
Within-chunk object matching utilities.

A detection is associated with an existing object only when all three gates pass:
  1. axis-aligned bounding boxes overlap enough (max of IoU and intersection-over-smaller-box)
  2. a sufficient fraction of points has a neighbour in the other cloud within a radius
  3. IGGT instance features agree (cosine similarity)

The geometric gating scheme (bbox prefilter + nearest-neighbour overlap) follows the
idea used in KeySG; the implementation here is our own.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


logger = logging.getLogger(__name__)


# ─── Geometric primitives ──────────────────────────────────────────────────


def _aabb(pcd: o3d.geometry.PointCloud, padding: float) -> Tuple[np.ndarray, np.ndarray]:
    """Axis-aligned bounding box (lo, hi) of a point cloud, grown by `padding`."""
    lo = np.asarray(pcd.get_min_bound(), dtype=np.float64) - padding
    hi = np.asarray(pcd.get_max_bound(), dtype=np.float64) + padding
    return lo, hi


def aabb_overlap_score(
    pcd1: o3d.geometry.PointCloud,
    pcd2: o3d.geometry.PointCloud,
    padding: float = 0.0,
) -> float:
    """
    Overlap score of two axis-aligned boxes: max(IoU, intersection / smaller box).

    The second term keeps a small partial view matched against a full view alive,
    which plain IoU would reject.
    """
    lo_a, hi_a = _aabb(pcd1, padding)
    lo_b, hi_b = _aabb(pcd2, padding)

    vol_a = float(np.prod(hi_a - lo_a))
    vol_b = float(np.prod(hi_b - lo_b))
    if vol_a <= 0.0 or vol_b <= 0.0:
        return 0.0

    edges = np.clip(np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b), 0.0, None)
    inter = float(np.prod(edges))
    if inter <= 0.0:
        return 0.0

    iou = inter / (vol_a + vol_b - inter)
    io_small = inter / min(vol_a, vol_b)
    return max(iou, io_small)


def _covered_fraction(src: np.ndarray, dst_tree: cKDTree, radius: float) -> float:
    """Fraction of `src` points whose nearest neighbour in `dst_tree` is closer than `radius`."""
    dist, _ = dst_tree.query(src, k=1)
    return float(np.count_nonzero(dist < radius)) / float(len(src))


def nn_overlap_ratio(
    pcd1: o3d.geometry.PointCloud,
    pcd2: o3d.geometry.PointCloud,
    radius: float = 0.010,
) -> float:
    """
    Symmetric nearest-neighbour overlap of two point clouds.

    For each cloud, measure the fraction of its points that lie within `radius`
    of the other cloud, and return the larger of the two fractions.
    """
    pts1 = np.asarray(pcd1.points, dtype=np.float64)
    pts2 = np.asarray(pcd2.points, dtype=np.float64)
    if len(pts1) == 0 or len(pts2) == 0:
        return 0.0

    tree1 = cKDTree(pts1)
    tree2 = cKDTree(pts2)
    return max(
        _covered_fraction(pts1, tree2, radius),
        _covered_fraction(pts2, tree1, radius),
    )


# ─── Matching function for chunk-local accumulator ─────────────────────────


def _iggt_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    if a is None or b is None:
        return 0.0
    return float(F.cosine_similarity(a.view(1, -1), b.view(1, -1)).item())


def match_detections_to_objects(
    detections: List[Dict],
    objects: List[Dict],
    iou_prefilter: float = 0.05,
    radius: float = 0.010,
    sim_thresh: float = 0.50,
    visual_thresh: float = 0.80,
) -> List[Optional[int]]:
    """
    각 detection 을 가장 매칭 잘 되는 기존 object 에 연결.

    AND 게이트:
      1) max(IoU, IoMin) >= iou_prefilter            (geometric feasibility)
      2) NN-radius overlap ratio >= sim_thresh       (spatial coverage)
      3) IGGT feature cosine >= visual_thresh        (within-chunk semantic)

    Returns
    -------
    match_indices : List[Optional[int]]  — detection 마다 obj_idx or None
    """
    match_indices: List[Optional[int]] = []
    for det in detections:
        best_idx: Optional[int] = None
        best_score = 0.0
        for obj_idx, obj in enumerate(objects):
            iou = aabb_overlap_score(det["pcd"], obj["pcd"])
            if iou < iou_prefilter:
                continue
            overlap = nn_overlap_ratio(det["pcd"], obj["pcd"], radius)
            if overlap < sim_thresh:
                continue
            vsim = _iggt_cos(det.get("iggt_ft"), obj.get("iggt_ft"))
            if vsim < visual_thresh:
                continue
            score = overlap + vsim
            if score > best_score:
                best_score = score
                best_idx = obj_idx
        match_indices.append(best_idx)
    return match_indices


def merge_duplicate_objects(
    objects: List[Dict],
    iou_prefilter: float = 0.05,
    radius: float = 0.010,
    sim_thresh: float = 0.65,
    visual_thresh: float = 0.80,
    merge_fn=None,
    **merge_kwargs,
) -> Tuple[List[Dict], Dict[str, str]]:
    """
    Chunk-local duplicate merge (post-hoc).
    `merge_fn` 은 (obj_i, obj_j, **merge_kwargs) → merged_obj 시그니처.
    실제 pcd/feature 병합은 호출자가 제공하는 merge_fn 위임 (object_manager.merge_into).
    """
    if len(objects) <= 1:
        return objects, {}

    merged_flags = [False] * len(objects)
    dup_id_mapping: Dict[str, str] = {}

    for i in range(len(objects)):
        if merged_flags[i]:
            continue
        for j in range(i + 1, len(objects)):
            if merged_flags[j]:
                continue
            iou = aabb_overlap_score(objects[i]["pcd"], objects[j]["pcd"])
            if iou < iou_prefilter:
                continue
            overlap = nn_overlap_ratio(
                objects[i]["pcd"], objects[j]["pcd"], radius
            )
            if overlap < sim_thresh:
                continue
            vsim = _iggt_cos(
                objects[i].get("iggt_ft"), objects[j].get("iggt_ft")
            )
            if vsim < visual_thresh:
                continue

            absorbed_id = objects[j]["id"]
            surviving_id = objects[i]["id"]
            if merge_fn is not None:
                objects[i] = merge_fn(objects[i], objects[j], **merge_kwargs)
            merged_flags[j] = True
            dup_id_mapping[absorbed_id] = surviving_id

    result = [o for o, m in zip(objects, merged_flags) if not m]
    removed = len(objects) - len(result)
    if removed > 0:
        logger.info(
            f"merge_duplicate_objects: {len(objects)} → {len(result)} "
            f"(merged {removed})"
        )
    return result, dup_id_mapping
