"""
mapping/pcd_utils.py
====================
3D Point Cloud 생성 및 처리 유틸리티.
GT world_points 기반 PCD 생성, voxel downsample, DBSCAN 노이즈 제거.
"""

from typing import Optional

import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors


# ── Adaptive DBSCAN eps defaults (v7.5+) ──────────────────────────────────────
# 점 분포(밀도)에 맞춰 eps를 자동으로 맞춤. 값 가져오는 순서:
#   1) process_pcd에 명시적 전달 → 그 값 사용
#   2) 기본값 (아래 모듈 상수)
ADAPTIVE_EPS_SAMPLE_RATE = 0.95   # kNN 거리 분포의 percentile
ADAPTIVE_EPS_MIN_SAMPLES = 10     # kNN 기준 이웃 수 (DBSCAN min_points와 별개)
ADAPTIVE_EPS_MIN = 0.015          # 하한 (너무 작아져 조각나는 것 방지)
ADAPTIVE_EPS_MAX = 0.15           # 상한 (너무 커져 다른 물체 흡수되는 것 방지)
ADAPTIVE_EPS_MODE = "sggt_clamped" # "sggt_clamped" | "dovsg_knn"
ADAPTIVE_EPS_MAX_POINTS = 2000    # eps 추정용 샘플 상한(시간 절약)

# ── DBSCAN cluster 유지 규칙 (v7.5+) ──────────────────────────────────────────
# None  : 가장 큰 cluster 하나만 유지 (기존 v7/v7_1 동작, 침대처럼 fragmented 큰
#         물체가 통째로 삭제될 수 있음)
# float : largest의 해당 비율 이상인 cluster를 모두 유지
#         (권장 0.05~0.15, ratio ≥ max(dbscan_min_points, ratio * largest_count))
# 런타임 변경: 다른 모듈에서 `pcd_utils.KEEP_CLUSTER_MIN_RATIO = 0.1` 식으로 설정.
KEEP_CLUSTER_MIN_RATIO: Optional[float] = None


def compute_adaptive_eps(
    points: np.ndarray,
    min_samples: int = ADAPTIVE_EPS_MIN_SAMPLES,
    sample_rate: float = ADAPTIVE_EPS_SAMPLE_RATE,
    eps_min: float = ADAPTIVE_EPS_MIN,
    eps_max: float = ADAPTIVE_EPS_MAX,
    mode: Optional[str] = None,
    max_points: Optional[int] = None,
) -> float:
    """
    점 분포에 맞춘 adaptive DBSCAN eps를 계산.

    각 점의 k번째(min_samples) 최근접 이웃 거리를 모두 모은 뒤
    오름차순 정렬하여 `sample_rate` percentile 값을 eps로 사용.
    → 조밀한 물체는 작은 eps, 성긴 물체는 큰 eps가 자동 적용됨.

    점이 너무 적으면 (`< min_samples + 1`) `eps_min`으로 안전 하한.
    """
    mode = ADAPTIVE_EPS_MODE if mode is None else mode
    max_points = ADAPTIVE_EPS_MAX_POINTS if max_points is None else max_points

    n = len(points)
    if n < min_samples + 1:
        return eps_min

    if max_points > 0 and n > max_points:
        sample_idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
        points = points[sample_idx]
        n = len(points)

    if mode == "dovsg_knn":
        k = min(min_samples, n)
        nn = NearestNeighbors(n_neighbors=k).fit(points)
        dists, _ = nn.kneighbors(points)
        kth = np.sort(dists[:, -1])
        idx = min(int(len(kth) * sample_rate), len(kth) - 1)
        return float(kth[idx])

    k = min(min_samples, n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(points)  # +1: 자기 자신 포함
    dists, _ = nn.kneighbors(points)
    kth = np.sort(dists[:, -1])  # 각 점의 k번째 이웃 거리

    idx = min(int(len(kth) * sample_rate), len(kth) - 1)
    eps = float(kth[idx])
    return float(np.clip(eps, eps_min, eps_max))


def create_masked_pcd(
    world_points: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    image_rgb: np.ndarray,
) -> Optional[o3d.geometry.PointCloud]:
    """
    GT world_points에서 mask 영역만 추출 → Open3D PointCloud.

    Parameters
    ----------
    world_points : (H, W, 3) — GT world coordinates (한 프레임)
    depth        : (H, W)    — GT depth (validity check용)
    mask         : (H, W)    — bool, 탐지된 객체 마스크
    image_rgb    : (H, W, 3) — uint8, PCD 색상용

    Returns
    -------
    o3d.geometry.PointCloud or None (유효 포인트 없을 때)
    """
    valid = (
        mask
        & (depth > 0)
        & np.isfinite(depth)
        & np.isfinite(world_points).all(axis=-1)
        & (np.linalg.norm(world_points, axis=-1) > 0)
    )

    n_valid = valid.sum()
    if n_valid == 0:
        return None

    pts = world_points[valid].astype(np.float64)
    # colinearity 방지용 미소 노이즈 (concept-graph 방식)
    pts += np.random.normal(0, 4e-3, pts.shape)

    colors = image_rgb[valid].astype(np.float64) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def process_pcd(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
    dbscan_remove_noise: bool = True,
    dbscan_eps: Optional[float] = 0.1,
    dbscan_min_points: int = 10,
) -> o3d.geometry.PointCloud:
    """
    Voxel downsample + optional DBSCAN 노이즈 제거.
    DBSCAN: 가장 큰 클러스터만 유지.

    Parameters
    ----------
    pcd               : 입력 포인트 클라우드
    voxel_size        : voxel grid 크기 (m)
    dbscan_remove_noise : DBSCAN 적용 여부
    dbscan_eps        : DBSCAN 이웃 반경.
                        None 또는 0 이하면 **adaptive** 모드
                        (객체의 점 분포에 맞춰 자동 계산, v7.5+)
    dbscan_min_points : DBSCAN 최소 포인트 수

    Returns
    -------
    처리된 o3d.geometry.PointCloud
    """
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

    if dbscan_remove_noise and len(pcd.points) > 0:
        if dbscan_eps is None or dbscan_eps <= 0:
            eps = compute_adaptive_eps(
                np.asarray(pcd.points),
                min_samples=dbscan_min_points,
            )
        else:
            eps = float(dbscan_eps)

        labels = np.array(
            pcd.cluster_dbscan(eps=eps, min_points=dbscan_min_points)
        )
        if labels.max() >= 0:
            unique, counts = np.unique(labels[labels >= 0], return_counts=True)
            if KEEP_CLUSTER_MIN_RATIO is None:
                # 기존 동작: 가장 큰 cluster 하나만 유지
                largest_label = unique[counts.argmax()]
                keep_indices = np.where(labels == largest_label)[0]
            else:
                # ratio 기반: largest × ratio 이상 크기의 cluster 모두 유지
                # (fragmented 큰 물체—예: 침대—가 통째로 삭제되는 것 방지)
                largest_count = int(counts.max())
                size_threshold = max(
                    int(dbscan_min_points),
                    int(largest_count * KEEP_CLUSTER_MIN_RATIO),
                )
                keep_labels = unique[counts >= size_threshold]
                keep_indices = np.where(np.isin(labels, keep_labels))[0]
            pcd = pcd.select_by_index(keep_indices)

    return pcd


def get_bbox(
    pcd: o3d.geometry.PointCloud,
) -> Optional[o3d.geometry.AxisAlignedBoundingBox]:
    """
    Axis-aligned bounding box 계산.

    Returns
    -------
    o3d.geometry.AxisAlignedBoundingBox or None (포인트 부족 시)
    """
    if len(pcd.points) < 4:
        return None
    return pcd.get_axis_aligned_bounding_box()
