"""
mapping/static_classifier.py
============================
구조적 바닥 지지 객체 탐지.

용도
----
Phase 7 Stage 2 (static/dynamic 분류) 진입 전, 객체의 XY footprint + center.z 정보만으로
"바닥에 직접 지지되는 객체(= static 후보)"와 "다른 객체 위에 얹힌 객체(= dynamic)"를
구조적으로 분리. GPT는 후보만 판정.

알고리즘
--------
1. 각 객체의 XY 포인트 → alpha shape (concave) footprint polygon
2. center.z 오름차순 스윕
   - 현재 객체의 footprint와 더 낮은 기존 객체의 footprint 간
     AABB pre-filter → polygon intersection 계산
   - overlap / self_area >= threshold 인 지지체가 있으면 blocked
3. blocked 아니면 floor-supported 후보

좌표계 가정
-----------
gravity-aligned, Z=up (mapping.coord_align로 로더에서 정렬됨).
floor_to_zero=True이면 floor ≈ 0.
"""

import logging
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from shapely.geometry import MultiPoint, MultiPolygon, Polygon

logger = logging.getLogger(__name__)

try:
    import alphashape as _alphashape
    _HAS_ALPHASHAPE = True
except ImportError:
    _HAS_ALPHASHAPE = False
    logger.warning("alphashape not available, falling back to convex hull for footprints")


# ══════════════════════════════════════════════════════════════════════════════
# Footprint 생성
# ══════════════════════════════════════════════════════════════════════════════

def build_footprint(
    points_xy: np.ndarray,
    alpha: float = 1.0,
    min_points: int = 3,
    jitter_std: float = 4e-3,
) -> Optional[Polygon]:
    """XY (N, 2) 포인트 → shapely Polygon.

    1순위: alphashape (concave). 실패/미설치 시 convex hull.
    MultiPolygon이면 최대 면적 조각 선택. area<=0이면 None.
    """
    if points_xy is None or len(points_xy) < min_points:
        return None
    xy = np.asarray(points_xy, dtype=np.float64)
    mask = np.isfinite(xy).all(axis=1)
    xy = xy[mask]
    if len(xy) < min_points:
        return None

    # 중복 제거 + 미세 지터 (삼각분할/alphashape 수치 안정화)
    try:
        xy = np.unique(xy, axis=0)
    except Exception:
        xy = np.asarray(list({(float(a), float(b)) for a, b in xy}), dtype=np.float64)
    if len(xy) < min_points:
        return None
    xy = xy + np.random.normal(0.0, jitter_std, xy.shape)

    poly: Optional[Polygon] = None
    if _HAS_ALPHASHAPE and len(xy) >= 4 and alpha > 0:
        try:
            p = _alphashape.alphashape(xy, alpha=alpha)
            if isinstance(p, MultiPolygon):
                p = max(p.geoms, key=lambda g: g.area) if len(p.geoms) else None
            if isinstance(p, Polygon) and p.area > 0:
                poly = p
        except Exception as e:
            logger.debug(f"alphashape failed ({e}) → convex hull fallback")

    if poly is None:
        p = MultiPoint(xy).convex_hull
        if isinstance(p, MultiPolygon):
            p = max(p.geoms, key=lambda g: g.area) if len(p.geoms) else None
        if isinstance(p, Polygon) and p.area > 0:
            poly = p

    if poly is None or poly.area <= 0:
        return None
    return poly


def annotate_footprints(
    objects: List[Dict],
    alpha: float = 1.0,
    min_points: int = 3,
    jitter_std: float = 4e-3,
    points_key: str = "pcd",
) -> None:
    """각 obj[points_key]에서 XY 포인트 추출 → footprint_poly / footprint_area / footprint_bounds 주입.

    obj[points_key]는 Open3D PointCloud (.points) 또는 numpy (N, 3) 배열이어야 함.
    """
    n_built, n_skipped = 0, 0
    for obj in objects:
        pts_src = obj.get(points_key)
        if pts_src is None:
            obj["footprint_poly"] = None
            obj["footprint_area"] = 0.0
            obj["footprint_bounds"] = None
            n_skipped += 1
            continue
        if hasattr(pts_src, "points"):
            pts = np.asarray(pts_src.points)
        else:
            pts = np.asarray(pts_src)
        if pts.ndim != 2 or pts.shape[1] < 2:
            obj["footprint_poly"] = None
            obj["footprint_area"] = 0.0
            obj["footprint_bounds"] = None
            n_skipped += 1
            continue

        poly = build_footprint(
            pts[:, :2], alpha=alpha, min_points=min_points, jitter_std=jitter_std
        )
        obj["footprint_poly"] = poly
        obj["footprint_area"] = float(poly.area) if poly is not None else 0.0
        obj["footprint_bounds"] = tuple(poly.bounds) if poly is not None else None
        if poly is None:
            n_skipped += 1
        else:
            n_built += 1
    logger.info(f"[static_classifier] footprints built: {n_built}, skipped: {n_skipped}")


# ══════════════════════════════════════════════════════════════════════════════
# 바닥 지지 탐지
# ══════════════════════════════════════════════════════════════════════════════

def get_z_extent(node_or_obj: Dict) -> Tuple[float, float]:
    """Return (z_min, z_max) for a node or object dict.

    Prefers ``z_min_robust`` / ``z_max_robust`` (pcd percentile, outlier
    resistant — set in ``run_instance_clip_mapping_v7_8.export_object_nodes_with_clip``).
    Falls back to AABB bbox z (``bbox_min[2]`` / ``bbox_max[2]``) when the
    robust fields are missing (legacy nodes, defective pcd, etc.).

    Centralizing this read means all spatial reasoning consistently uses the
    outlier-robust z extent without each call site having to know about the
    fallback chain.
    """
    zlo = node_or_obj.get("z_min_robust")
    zhi = node_or_obj.get("z_max_robust")
    if zlo is not None and zhi is not None:
        return float(zlo), float(zhi)
    bm = node_or_obj.get("bbox_min") or [0.0, 0.0, 0.0]
    bx = node_or_obj.get("bbox_max") or [0.0, 0.0, 0.0]
    return float(bm[2]), float(bx[2])


def _aabb_overlap(b1: Tuple[float, float, float, float],
                  b2: Tuple[float, float, float, float]) -> bool:
    """axis-aligned bbox 겹침 여부 (2D)."""
    if b1 is None or b2 is None:
        return False
    return not (b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1])


def _object_center_z(obj: Dict) -> Optional[float]:
    """center 필드 → pcd 평균 → bbox 중점 순으로 fallback."""
    c = obj.get("center")
    if c is not None:
        try:
            return float(c[2])
        except Exception:
            pass
    pcd = obj.get("pcd")
    if pcd is not None:
        try:
            pts = np.asarray(pcd.points) if hasattr(pcd, "points") else np.asarray(pcd)
            if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 0:
                return float(np.mean(pts[:, 2]))
        except Exception:
            pass
    bm = obj.get("bbox_min")
    bM = obj.get("bbox_max")
    if bm is not None and bM is not None:
        try:
            return float((bm[2] + bM[2]) / 2.0)
        except Exception:
            pass
    return None


def find_floor_supported(
    objects: List[Dict],
    overlap_thresh: float = 0.20,
) -> Tuple[Set[int], Dict[int, List[int]]]:
    """
    바닥 지지 후보 탐지.

    각 obj에 다음 필드 필요:
      - "index"            : int (반환값으로 사용)
      - "center"           : [x, y, z]
      - "footprint_poly"   : shapely.Polygon or None
      - "footprint_bounds" : (minx, miny, maxx, maxy) or None

    Returns
    -------
    floor_supported_indices : 바닥 지지 후보 (obj["index"] 기준 set)
    blocked_by_map          : {index: [lower_idx, ...]} (정보용)
    """
    valid = [o for o in objects if o.get("footprint_poly") is not None
             and _object_center_z(o) is not None]
    invalid = [o for o in objects if o not in valid]
    for o in invalid:
        logger.debug(f"skip obj idx={o.get('index')} (no footprint or center)")

    ordered = sorted(valid, key=lambda o: _object_center_z(o))

    floor_supported: Set[int] = set()
    blocked_by: Dict[int, List[int]] = {}
    processed_lower: List[Dict] = []   # center.z 낮은 순으로 쌓임

    for obj in ordered:
        self_poly: Polygon = obj["footprint_poly"]
        self_bounds = obj["footprint_bounds"]
        self_area = float(self_poly.area)
        self_idx = int(obj["index"])

        blockers: List[int] = []
        if self_area > 0:
            for base in processed_lower:
                if not _aabb_overlap(self_bounds, base["footprint_bounds"]):
                    continue   # 빠른 거부
                base_poly: Polygon = base["footprint_poly"]
                try:
                    inter = self_poly.intersection(base_poly)
                except Exception:
                    continue
                if inter.is_empty:
                    continue
                ratio = float(inter.area) / self_area
                if ratio >= overlap_thresh:
                    blockers.append(int(base["index"]))
                    # early exit 가능하지만, blocked_by 기록을 위해 끝까지 보기도 함
                    # 성능 위해 첫 blocker에서 break 원하면 아래 라인 활성:
                    break

        if blockers:
            blocked_by[self_idx] = blockers
        else:
            floor_supported.add(self_idx)

        processed_lower.append(obj)

    logger.info(
        f"[static_classifier] floor_supported: {len(floor_supported)}/{len(valid)} "
        f"(blocked: {len(blocked_by)}, invalid: {len(invalid)})"
    )
    return floor_supported, blocked_by
