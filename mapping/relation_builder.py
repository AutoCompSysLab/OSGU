"""
mapping/relation_builder.py
===========================
Rough spatial relation: static → [dynamic, ...]

각 dynamic 객체가 어느 static에 러프하게 연관되는지 (위/안에 있는지) 결정.
- XY footprint overlap (alpha-shape 기반)
- Z 조건: s_bot 이하 불가 / s_top + MAX_ABOVE 이상 불가 (책장 안 + 위 모두 커버)
- 천장 마운트(ceiling light 등) 배제

multi-parent 없음. dynamic 1개 → 최대 1개 static.
dynamic-dynamic 관계는 이 단계에서 만들지 않음.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from mapping.static_classifier import get_z_extent

logger = logging.getLogger(__name__)


def _poly_from_node(node: Dict):
    """node["footprint_poly"] (GeoJSON-like dict 또는 shapely) → shapely polygon."""
    fp = node.get("footprint_poly")
    if fp is None:
        return None
    # 이미 shapely 객체면 그대로
    try:
        from shapely.geometry import shape
    except ImportError:
        return None
    if hasattr(fp, "is_valid"):
        return fp if fp.is_valid and not fp.is_empty else None
    # dict-like (geojson)
    try:
        poly = shape(fp)
        return poly if poly.is_valid and not poly.is_empty else None
    except Exception:
        return None


def build_rough_relations(
    nodes: List[Dict],
    ceiling_z: float,
    overlap_thresh: float = 0.3,
    max_above: float = 0.5,
    z_tolerance: float = 0.05,
    ceiling_exclude: float = 0.3,
) -> Tuple[Dict[int, List[int]], Dict[int, Optional[int]], List[Dict]]:
    """
    Returns
    -------
    rough_children  : {static_idx: [dynamic_idx, ...]}
    rough_related   : {dynamic_idx: static_idx | None}
    edges           : [{static_idx, dynamic_idx, overlap_ratio, vertical_gap, in_bbox}, ...]
    """
    statics = [n for n in nodes if n.get("object_type") == "static"]
    dynamics = [n for n in nodes if n.get("object_type") == "dynamic"]

    ceiling_cutoff = ceiling_z - ceiling_exclude
    rough_children: Dict[int, List[int]] = {s["index"]: [] for s in statics}
    rough_related: Dict[int, Optional[int]] = {}
    edges: List[Dict] = []

    # static polygon 미리 cache
    static_polys = []
    for s in statics:
        sp = _poly_from_node(s)
        if sp is None or sp.area == 0:
            continue
        static_polys.append((s, sp))

    for d in dynamics:
        d_idx = int(d["index"])
        rough_related[d_idx] = None

        d_poly = _poly_from_node(d)
        if d_poly is None or d_poly.area == 0:
            continue

        d_bbox_min = d.get("bbox_min")
        d_bbox_max = d.get("bbox_max")
        if d_bbox_min is None or d_bbox_max is None:
            continue
        d_bot, d_top = get_z_extent(d)   # robust pcd percentile, bbox fallback

        # 천장 마운트 배제
        if d_top > ceiling_cutoff:
            continue

        best: Optional[Tuple[float, float, int, float, bool]] = None
        # best = (overlap_ratio, -gap, static_idx, gap, in_bbox)

        for s, s_poly in static_polys:
            s_bbox_min = s.get("bbox_min")
            s_bbox_max = s.get("bbox_max")
            if s_bbox_min is None or s_bbox_max is None:
                continue
            s_bot, s_top = get_z_extent(s)   # robust pcd percentile, bbox fallback

            # Z 조건: d_bot이 s_bot 이상 AND s_top + MAX_ABOVE 이하
            if d_bot < s_bot - z_tolerance:
                continue
            if d_bot > s_top + max_above:
                continue

            # XY 겹침: d footprint의 overlap_ratio
            try:
                inter = d_poly.intersection(s_poly).area
            except Exception:
                continue
            if inter <= 0:
                continue
            overlap_ratio = inter / d_poly.area
            if overlap_ratio < overlap_thresh:
                continue

            # gap: d가 s 위면 양수, s 안에 있으면 0
            gap = max(0.0, d_bot - s_top)
            in_bbox = gap == 0.0
            # 우선순위: (overlap_ratio 큰 것, gap 작은 것)
            key = (overlap_ratio, -gap)
            if best is None or key > (best[0], best[1]):
                best = (overlap_ratio, -gap, int(s["index"]), gap, in_bbox)

        if best is not None:
            overlap_ratio, _, s_idx, gap, in_bbox = best
            rough_children[s_idx].append(d_idx)
            rough_related[d_idx] = s_idx
            edges.append({
                "static_idx": s_idx,
                "dynamic_idx": d_idx,
                "overlap_ratio": round(overlap_ratio, 3),
                "vertical_gap": round(gap, 3),
                "in_bbox": bool(in_bbox),
            })

    logger.info(
        f"Rough relations: {len(edges)} edges built "
        f"({len(statics)} statics, {len(dynamics)} dynamics; "
        f"unmatched dynamics: {sum(1 for v in rough_related.values() if v is None)})"
    )
    return rough_children, rough_related, edges
