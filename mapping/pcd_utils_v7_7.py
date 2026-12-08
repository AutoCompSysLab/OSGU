"""
mapping/pcd_utils_v7_7.py
=========================
v7_7 전용 PCD denoise — 큰 fragmented 객체 (침대, 소파 등)의 분할된
sub-mask를 함께 보존.

기존 mapping/pcd_utils.py의 process_pcd:
  - KEEP_CLUSTER_MIN_RATIO=None  → 가장 큰 cluster 1개만 유지
  - KEEP_CLUSTER_MIN_RATIO=float → ratio 이상 모든 cluster (거리 무관)

v7_7 process_pcd_v7_7 — **단일 정책** (모든 호출에 동일하게 적용):
  - **크기**: count >= max(min_points, largest_count * keep_ratio)
  - **거리**: cluster centroid가 largest centroid 기준 max_fragment_dist 이내

기존 mapping/pcd_utils.py는 수정 X (다른 버전 사용 그대로).
v7_7만 main()에서 monkey-patch로 활성화.

ENV vars (override):
  V7_7_KEEP_RATIO   (default 0.10)
  V7_7_FRAG_DIST    (default 1.5 m)

dbscan_min_points는 caller가 cfg.DBSCAN_MIN_POINTS (기본 10)로 전달 → 그대로 사용.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import open3d as o3d

# 기존 모듈에서 가져옴 (수정 X — 격리)
from mapping.pcd_utils import compute_adaptive_eps

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# 단일 정책 (모든 호출에 동일 적용)
# ════════════════════════════════════════════════════════════════════════════

# 환경변수로 override 가능
KEEP_RATIO        = float(os.environ.get("V7_7_KEEP_RATIO", "0.10"))
MAX_FRAGMENT_DIST = float(os.environ.get("V7_7_FRAG_DIST",  "1.5"))


def process_pcd_v7_7(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
    dbscan_remove_noise: bool = True,
    dbscan_eps: Optional[float] = None,
    dbscan_min_points: int = 10,
    keep_ratio: float = 0.10,
    max_fragment_dist: float = 1.5,
) -> o3d.geometry.PointCloud:
    """
    Voxel downsample + DBSCAN + ratio AND distance 필터.

    같은 객체가 occlusion/depth gap으로 여러 cluster로 쪼개진 경우
    (예: 침대 머리쪽 + 옆면) 모두 보존.

    Parameters
    ----------
    pcd                : 입력 PCD
    voxel_size         : voxel 크기 (m)
    dbscan_remove_noise: DBSCAN 활성화
    dbscan_eps         : DBSCAN 이웃 반경. None/<=0 이면 adaptive
    dbscan_min_points  : DBSCAN 최소 점 수
    keep_ratio         : largest × ratio 이상 크기인 cluster만 유지 (0.10 = 10%)
    max_fragment_dist  : largest centroid 기준 이 거리 이내 cluster만 유지 (m)

    Returns
    -------
    o3d.geometry.PointCloud (largest + 가까운 fragment + 노이즈 제거)
    """
    if pcd is None:
        return pcd

    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

    if not dbscan_remove_noise:
        return pcd
    if len(pcd.points) == 0:
        return pcd

    # eps: adaptive or explicit
    points = np.asarray(pcd.points)
    if dbscan_eps is None or dbscan_eps <= 0:
        eps = compute_adaptive_eps(points, min_samples=dbscan_min_points)
    else:
        eps = float(dbscan_eps)

    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=dbscan_min_points))

    # 모두 noise (cluster 없음) → 원본 유지 (보수적)
    if labels.max() < 0:
        return pcd

    # cluster 통계
    valid_mask = labels >= 0
    unique, counts = np.unique(labels[valid_mask], return_counts=True)

    # 단일 cluster — 그것만 (기존 동작과 동일)
    if len(unique) == 1:
        largest_label = unique[0]
        keep_indices = np.where(labels == largest_label)[0]
        return pcd.select_by_index(keep_indices)

    # largest cluster + centroid
    largest_idx = int(counts.argmax())
    largest_label = int(unique[largest_idx])
    largest_count = int(counts[largest_idx])
    largest_pts = points[labels == largest_label]
    largest_centroid = largest_pts.mean(axis=0)

    # size threshold
    size_threshold = max(int(dbscan_min_points),
                          int(largest_count * keep_ratio))

    # 후보 cluster 평가: size + distance
    keep_labels = [largest_label]
    for lbl, cnt in zip(unique, counts):
        lbl_int = int(lbl)
        if lbl_int == largest_label:
            continue
        if int(cnt) < size_threshold:
            continue
        cluster_pts = points[labels == lbl_int]
        cluster_centroid = cluster_pts.mean(axis=0)
        dist = float(np.linalg.norm(cluster_centroid - largest_centroid))
        if dist > max_fragment_dist:
            continue
        keep_labels.append(lbl_int)

    keep_set = set(keep_labels)
    keep_indices = np.where(np.isin(labels, list(keep_set)))[0]
    return pcd.select_by_index(keep_indices)


# ════════════════════════════════════════════════════════════════════════════
# Monkey-patch helper — main()에서 호출되어야 v7_5/v7_3 영향 없음
# ════════════════════════════════════════════════════════════════════════════

def _patched_process_pcd(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
    dbscan_remove_noise: bool = True,
    dbscan_eps: Optional[float] = None,
    dbscan_min_points: int = 10,
) -> o3d.geometry.PointCloud:
    """
    Patched process_pcd — 단일 정책으로 모든 호출에 동일 적용.

    caller의 dbscan_min_points는 그대로 사용 (cfg.DBSCAN_MIN_POINTS, 기본 10).
    """
    return process_pcd_v7_7(
        pcd                = pcd,
        voxel_size         = voxel_size,
        dbscan_remove_noise= dbscan_remove_noise,
        dbscan_eps         = dbscan_eps,
        dbscan_min_points  = dbscan_min_points,
        keep_ratio         = KEEP_RATIO,
        max_fragment_dist  = MAX_FRAGMENT_DIST,
    )


def activate_v7_7_pcd(
    keep_ratio: Optional[float] = None,
    max_fragment_dist: Optional[float] = None,
) -> None:
    """
    v7_7 단일 정책 process_pcd로 monkey-patch.

    sys.modules 전체에서 process_pcd가 원본을 가리키는 모든 모듈을 patch.

    인자가 주어지면 모듈 전역 KEEP_RATIO / MAX_FRAGMENT_DIST 덮어씀.

    - mapping/pcd_utils.py 소스 자체는 수정 X
    - 다른 프로세스의 v7_5 / v7_3은 영향 없음
    - main()에서 호출 — 단순 import 부작용 없음
    """
    import sys
    global KEEP_RATIO, MAX_FRAGMENT_DIST
    from mapping import pcd_utils as _pcd_utils

    # 인자 override
    if keep_ratio is not None:
        KEEP_RATIO = float(keep_ratio)
    if max_fragment_dist is not None:
        MAX_FRAGMENT_DIST = float(max_fragment_dist)

    original_func = _pcd_utils.process_pcd

    # sys.modules 전체 스캔 — process_pcd 원본 가리키는 모든 모듈 patch
    patched_modules = []
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        try:
            attr = getattr(mod, "process_pcd", None)
        except Exception:
            continue
        if attr is original_func:
            try:
                setattr(mod, "process_pcd", _patched_process_pcd)
                patched_modules.append(mod_name)
            except Exception:
                pass

    _pcd_utils.process_pcd = _patched_process_pcd
    if "mapping.pcd_utils" not in patched_modules:
        patched_modules.append("mapping.pcd_utils")

    logger.info(
        f"[v7_7] process_pcd patched in {len(patched_modules)} module(s): "
        f"{patched_modules}  (keep_ratio={KEEP_RATIO}, "
        f"max_fragment_dist={MAX_FRAGMENT_DIST}m)"
    )
