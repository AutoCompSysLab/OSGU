"""
mapping/semantic_edges.py
=========================
Step I/J/K — Semantic edge inference via MLLM (GPT-4o vision).

Step I: Keyframe selection (set cover) for each static group.
Step J: MLLM relation inference for (static, [dynamics]) groups.
Step K: MLLM relation inference for unmatched dynamics (no rough parent).

Design principles
-----------------
- Labels may be inaccurate. MLLM judges from image + 3D bbox only.
- "none" is reserved for genuinely unrelated pairs, NOT for label mismatches.
- Middle debug artifacts (keyframe images + selection log) saved for audit.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Palette & constants
# ══════════════════════════════════════════════════════════════════════════════

RED_STATIC = (255, 60, 60)

DYNAMIC_COLORS: List[Tuple[Tuple[int, int, int], str]] = [
    ((60, 100, 255), "BLUE"),
    ((60, 200, 100), "GREEN"),
    ((255, 220, 60), "YELLOW"),
    ((60, 200, 220), "CYAN"),
    ((220, 60, 200), "MAGENTA"),
    ((255, 140, 40), "ORANGE"),
    ((160, 80, 200), "PURPLE"),
    ((255, 100, 180), "PINK"),
]

GROUP_PALETTE: List[Tuple[Tuple[int, int, int], str]] = [
    ((60, 100, 255), "BLUE"),
    ((60, 200, 100), "GREEN"),
    ((255, 220, 60), "YELLOW"),
    ((60, 200, 220), "CYAN"),
    ((220, 60, 200), "MAGENTA"),
    ((255, 140, 40), "ORANGE"),
    ((160, 80, 200), "PURPLE"),
    ((255, 100, 180), "PINK"),
    ((255, 60, 60),  "RED"),
]

VALID_RELATIONS = {
    "on", "in", "above", "under", "attached_to",
    "against", "near", "with", "has", "none",
}

RELATION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "on":          (255, 230,   0),
    "in":          (100, 200, 100),
    "above":       (100, 100, 255),
    "under":       (100, 150, 200),
    "attached_to": (255, 100, 100),
    "against":     (200, 100, 200),
    "near":        (180, 180, 180),
    "with":        (255, 180, 100),
    "has":         (230, 230, 100),
}


# ══════════════════════════════════════════════════════════════════════════════
# I/O helpers
# ══════════════════════════════════════════════════════════════════════════════

def _encode_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _normalize_obj_to_masks(obj_to_masks: Optional[Dict]) -> Dict[str, List]:
    """UUID/str 혼용 가능한 키를 str로 통일."""
    if not obj_to_masks:
        return {}
    return {str(k): v for k, v in obj_to_masks.items()}


def _frames_with_mask(obj_id_str: str, by_str: Dict[str, List]) -> Set[int]:
    return {int(e[0]) for e in by_str.get(obj_id_str, [])}


def _mask_for_frame(
    obj_id_str: str, frame_idx: int, by_str: Dict[str, List]
) -> Optional[np.ndarray]:
    for e in by_str.get(obj_id_str, []):
        if int(e[0]) == int(frame_idx):
            return np.asarray(e[1]).astype(bool)
    return None


def _resize_mask(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    if mask.shape[:2] == (h, w):
        return mask.astype(bool)
    return cv2.resize(
        mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    ).astype(bool)


def _overlay_masks(
    img_rgb: np.ndarray,
    masks_colors: List[Tuple[np.ndarray, Tuple[int, int, int]]],
    alpha: float = 0.35,
    contour_thickness: int = 3,
    small_area_px: Optional[int] = None,
    small_alpha: float = 0.20,
    adaptive_thickness: bool = False,
    max_adaptive_thickness: int = 3,
    tiny_area_px: Optional[int] = None,
) -> np.ndarray:
    """Paint mask fills + draw contours on an RGB image.

    `small_area_px` triggers `small_alpha` for tiny masks so the fill is more
    visible (a thin contour alone is easy to miss in busy scenes).

    `adaptive_thickness=True` makes per-object contour scale with sqrt(area),
    clamped to [1, max_adaptive_thickness] — so small objects don't get
    drowned by a thick line and large objects don't get an overpowering one.

    `tiny_area_px`: when set and a mask's area < tiny_area_px, that mask's
    contour is omitted entirely (relies on fill only).
    """
    out = img_rgb.copy().astype(np.float32)
    for mask, color in masks_colors:
        if mask is None or mask.sum() == 0:
            continue
        eff_alpha = alpha
        if small_area_px is not None and int(mask.sum()) < int(small_area_px):
            eff_alpha = small_alpha
        if eff_alpha > 0:
            out[mask] = out[mask] * (1 - eff_alpha) + np.array(color, dtype=np.float32) * eff_alpha
    out = np.clip(out, 0, 255).astype(np.uint8)
    for mask, color in masks_colors:
        if mask is None or mask.sum() == 0:
            continue
        area = int(mask.sum())
        if tiny_area_px is not None and area < int(tiny_area_px):
            continue   # skip contour for very tiny masks
        if adaptive_thickness and area > 0:
            t = max(1, min(int(max_adaptive_thickness),
                           int(round((area ** 0.5) / 50.0))))
        else:
            t = max(1, int(contour_thickness))
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(out, contours, -1, color, t)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Pairwise 3D geometry helpers — perspective-independent measures that the
# prompt exposes so the MLLM can disambiguate "on / above / next-to /
# unrelated" without relying on the 2D image's perspective.
# ──────────────────────────────────────────────────────────────────────────────


def _xy_overlap_ratio(a: Dict, b: Dict) -> float:
    """Intersection over MIN-area in the XY plane. 0 = no overlap, 1 = nested.

    Uses the alphashape footprint (`footprint_poly`, a shapely Polygon
    computed in Phase 10 Step C) when available — this gives the actual
    occupied XY shape rather than a loose AABB rectangle, eliminating the
    AABB artifact where a large/elongated object's bbox falsely overlaps a
    distant one. Falls back to AABB rectangle intersection if either
    object lacks a valid footprint polygon.
    """
    pa = a.get("footprint_poly")
    pb = b.get("footprint_poly")
    if pa is not None and pb is not None:
        try:
            pa_area = float(getattr(pa, "area", 0.0) or 0.0)
            pb_area = float(getattr(pb, "area", 0.0) or 0.0)
            if pa_area > 1e-9 and pb_area > 1e-9:
                inter = float(pa.intersection(pb).area)
                return float(inter / max(min(pa_area, pb_area), 1e-9))
        except Exception:
            pass   # shapely failure → fall through to AABB

    # AABB rectangle fallback (legacy behavior)
    am, ax = a.get("bbox_min"), a.get("bbox_max")
    bm, bx = b.get("bbox_min"), b.get("bbox_max")
    if not (am and ax and bm and bx):
        return 0.0
    ix = max(0.0, min(ax[0], bx[0]) - max(am[0], bm[0]))
    iy = max(0.0, min(ax[1], bx[1]) - max(am[1], bm[1]))
    inter = ix * iy
    a_area = max((ax[0] - am[0]) * (ax[1] - am[1]), 1e-9)
    b_area = max((bx[0] - bm[0]) * (bx[1] - bm[1]), 1e-9)
    return float(inter / max(min(a_area, b_area), 1e-9))


def _z_overlap_meters(a: Dict, b: Dict) -> float:
    """Signed z-axis overlap in meters.
    Positive = the two z-ranges overlap by that many meters.
    Zero     = touching at exactly one z plane.
    Negative = gap of that many meters between the two z-ranges.

    Uses ``static_classifier.get_z_extent`` (robust pcd percentile, bbox
    fallback) so outliers can't drag z_min/z_max around.
    """
    from mapping.static_classifier import get_z_extent
    am, ax = a.get("bbox_min"), a.get("bbox_max")
    bm, bx = b.get("bbox_min"), b.get("bbox_max")
    if not (am and ax and bm and bx):
        return 0.0
    az_min, az_max = get_z_extent(a)
    bz_min, bz_max = get_z_extent(b)
    return float(min(az_max, bz_max) - max(az_min, bz_min))


def _bbox_gap_3d_m(a: Dict, b: Dict) -> float:
    """Shortest 3D distance between the two bboxes' surfaces (m).
    0 if the bboxes overlap or touch.

    XY components from bbox (axis-aligned). Z from robust pcd percentile
    (via ``static_classifier.get_z_extent``).
    """
    from mapping.static_classifier import get_z_extent
    am, ax = a.get("bbox_min"), a.get("bbox_max")
    bm, bx = b.get("bbox_min"), b.get("bbox_max")
    if not (am and ax and bm and bx):
        return float("inf")
    az_min, az_max = get_z_extent(a)
    bz_min, bz_max = get_z_extent(b)
    gap_x = max(0.0, max(am[0] - bx[0], bm[0] - ax[0]))
    gap_y = max(0.0, max(am[1] - bx[1], bm[1] - ax[1]))
    gap_z = max(0.0, max(az_min - bz_max, bz_min - az_max))
    return float((gap_x ** 2 + gap_y ** 2 + gap_z ** 2) ** 0.5)


def _build_pairwise_geometry_block(
    all_idxs: List[int],
    nodes_by_idx: Dict[int, Dict],
) -> str:
    """Pairwise xy_overlap / z_overlap / bbox_gap table for the given idxs.

    Used by Stage 1 (equal-status group) prompts where there is no
    privileged center; for red-centric prompts we instead inline these
    fields per non-red line.

    Returns the legend block + the table; empty string if fewer than 2
    valid objects.
    """
    import itertools as _it
    objs = [(i, nodes_by_idx.get(int(i))) for i in all_idxs]
    objs = [(i, n) for i, n in objs if n is not None]
    if len(objs) < 2:
        return ""
    rows: List[str] = []
    for (a_idx, a), (b_idx, b) in _it.combinations(objs, 2):
        xy = _xy_overlap_ratio(a, b)
        zo = _z_overlap_meters(a, b)
        gap = _bbox_gap_3d_m(a, b)
        rows.append(
            f"  ({a_idx:>3}, {b_idx:<3}): "
            f"xy_overlap={xy:.2f}, z_overlap={zo:+.2f}m, bbox_gap={gap:.2f}m"
        )
    return _PAIRWISE_GEOMETRY_LEGEND + "\n" + "\n".join(rows) + "\n"


_PAIRWISE_GEOMETRY_LEGEND = """===== Pairwise 3D geometry legend (perspective-independent) =====

The pair-wise measurements below are computed from the world-frame 3D
bounding boxes (NOT from the 2D image; safe from perspective foreshortening
or camera angle).

  xy_overlap : fraction of the SMALLER XY footprint that lies inside the
               OTHER object's XY footprint when both are projected to the
               floor plane. 0 = no overlap, 1 = fully nested.
  z_overlap  : signed meters of vertical (z-axis) overlap.
               positive = z-ranges overlap by that many meters,
               0        = touching at exactly one z plane,
               negative = gap of that many meters between the z-ranges.
  bbox_gap   : shortest 3D distance between the two bbox surfaces (m).
               0 = the bboxes touch or overlap.

Use these as SUPPORTING 3D evidence alongside the raw image. Visual
evidence in the image is primary; the 3D measurements help disambiguate
when the image alone is ambiguous (occlusion, perspective foreshortening,
similar-looking surfaces).
"""


def _obj_summary_line(node: Dict, color_name: str = "") -> str:
    """One-line object summary for prompt building.

    Label tone depends on `clip_label_source`:
      - "relabel_v7_8" → "label" (verified by vision, conf=X) — trust it
      - otherwise      → "hypothesis_label" (VERIFY via image before using)
    3D fields (center + dims + z_range) are always given so the MLLM can
    cross-check with the image. Z values come from the robust pcd
    percentile (``static_classifier.get_z_extent``) when available — outlier
    resistant. XY uses bbox.
    """
    from mapping.static_classifier import get_z_extent
    label = node.get("clip_label") or "unknown"
    bm = node.get("bbox_min") or [0, 0, 0]
    bx = node.get("bbox_max") or [0, 0, 0]
    z_lo, z_hi = get_z_extent(node)
    dims = [
        round(bx[0] - bm[0], 2),
        round(bx[1] - bm[1], 2),
        round(z_hi - z_lo, 2),
    ]
    center = [
        round((bm[0] + bx[0]) / 2.0, 2),
        round((bm[1] + bx[1]) / 2.0, 2),
        round((z_lo + z_hi) / 2.0, 2),
    ]
    prefix = f"{color_name}: " if color_name else ""

    if node.get("clip_label_source") == "relabel_v7_8":
        conf = float(node.get("clip_label_confidence", 0.0) or 0.0)
        label_field = (
            f"label=\"{label}\" (verified by vision, conf={conf:.2f})"
        )
    else:
        label_field = (
            f"hypothesis_label=\"{label}\" (VERIFY via image before using)"
        )
    return (
        f"{prefix}idx={node['index']}, {label_field}, "
        f"bbox_dims(dx,dy,dz)={dims} m, "
        f"center=({center[0]}, {center[1]}, {center[2]}) m, "
        f"z_range=[{z_lo:.2f}, {z_hi:.2f}] m"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Step I — Keyframe selection (set cover greedy)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class StaticGroup:
    static_idx: int
    frame: int
    visible_dynamics: List[int] = field(default_factory=list)


def _closest_3d(node_a: Dict, node_b: Dict) -> float:
    """Centroid 3D 거리."""
    am, ax = node_a.get("bbox_min"), node_a.get("bbox_max")
    bm, bx = node_b.get("bbox_min"), node_b.get("bbox_max")
    if not am or not ax or not bm or not bx:
        return float("inf")
    a_c = np.array([(am[i] + ax[i]) / 2.0 for i in range(3)], dtype=np.float64)
    b_c = np.array([(bm[i] + bx[i]) / 2.0 for i in range(3)], dtype=np.float64)
    return float(np.linalg.norm(a_c - b_c))


def _select_nearby_visible(
    primary_node: Dict,
    frame: int,
    all_nodes: List[Dict],
    obj_to_masks_by_str: Dict[str, List],
    background_labels: Set[str],
    max_n: int,
) -> List[int]:
    """해당 frame에 mask 있는 다른 객체 중, 배경 제외, 3D 거리 가까운 순 max_n개."""
    primary_idx = primary_node["index"]
    cands: List[Tuple[float, int]] = []
    for n in all_nodes:
        if n["index"] == primary_idx:
            continue
        lbl = (n.get("clip_label") or "").strip().lower()
        if lbl in background_labels:
            continue
        n_id = str(n.get("id", ""))
        frames = _frames_with_mask(n_id, obj_to_masks_by_str)
        if int(frame) not in frames:
            continue
        d = _closest_3d(primary_node, n)
        cands.append((d, int(n["index"])))
    cands.sort(key=lambda x: x[0])
    return [idx for _, idx in cands[:max_n]]


def select_keyframes(
    nodes: List[Dict],
    rough_children: Dict[int, List[int]],
    obj_to_masks_by_str: Dict[str, List],
    max_keyframes_per_group: int = 3,
    nearby_n_for_solo: int = 6,
    background_labels: Optional[Set[str]] = None,
) -> Tuple[List[StaticGroup], List[int], Dict]:
    """
    Keyframe 선정.

    - Static with children : set cover greedy (기존)
    - Static without children: top keyframe 선정 + 그 frame에 visible한 주변 객체
                               (배경 제외, 3D 거리순 max N) 을 그룹에 포함
    → 모두 StaticGroup 으로 통일됨 (solo의 visible_dynamics에 nearby 담김)

    Returns
    -------
    groups     : List[StaticGroup] — 모든 그룹 (children 기반 + solo+nearby)
    uncoverable: [d_idx, ...] — 커버 안 된 자식 → Step K
    log        : 디버그 선정 이력
    """
    if background_labels is None:
        background_labels = {"floor", "wall", "ceiling", "shower floor"}

    by_idx = {n["index"]: n for n in nodes}
    groups: List[StaticGroup] = []
    uncoverable: List[int] = []
    log: Dict[str, Any] = {
        "groups": [],
        "solo_static_with_nearby": [],
        "uncoverable_children": [],
    }

    for s_idx, children in rough_children.items():
        s_node = by_idx.get(s_idx)
        if s_node is None:
            continue
        s_id = str(s_node.get("id", ""))
        s_frames = _frames_with_mask(s_id, obj_to_masks_by_str)
        s_topk = list(s_node.get("clip_topk_frames") or [])

        if not children:
            # 자식 없는 static — top keyframe + 그 frame에서 visible한 주변 객체
            top_frame = s_topk[0] if s_topk else (
                next(iter(s_frames), None) if s_frames else None
            )
            if top_frame is None:
                continue
            nearby = _select_nearby_visible(
                s_node, int(top_frame), nodes, obj_to_masks_by_str,
                background_labels, nearby_n_for_solo,
            )
            groups.append(StaticGroup(
                static_idx=int(s_idx), frame=int(top_frame),
                visible_dynamics=list(nearby),
            ))
            log["solo_static_with_nearby"].append({
                "static_idx": int(s_idx),
                "frame": int(top_frame),
                "nearby_included": list(nearby),
                "reason": "no rough children; included visible nearby objects",
            })
            continue

        # Set cover greedy
        uncovered = set(children)
        iteration = 0
        iter_log: List[Dict] = []

        d_frames_cache: Dict[int, Set[int]] = {}
        for d in children:
            d_node = by_idx.get(d)
            d_frames_cache[d] = _frames_with_mask(
                str(d_node.get("id", "")), obj_to_masks_by_str
            ) if d_node is not None else set()

        while uncovered and iteration < max_keyframes_per_group:
            iteration += 1
            best: Optional[Tuple[int, int, int, List[int]]] = None
            for f in s_frames:
                covered = [d for d in uncovered if int(f) in d_frames_cache[d]]
                if not covered:
                    continue
                rank = s_topk.index(int(f)) if int(f) in s_topk else (
                    len(s_topk) + 100
                )
                key = (len(covered), -rank, int(f))
                if best is None or key > best[:3]:
                    best = (len(covered), -rank, int(f), covered)

            if best is None:
                break

            _, _, f, covered = best
            groups.append(StaticGroup(
                static_idx=int(s_idx), frame=int(f),
                visible_dynamics=list(covered),
            ))
            iter_log.append({
                "iteration": iteration,
                "frame_picked": int(f),
                "dynamics_covered_here": list(covered),
                "uncovered_after": sorted(uncovered - set(covered)),
            })
            uncovered -= set(covered)

        if uncovered:
            uncoverable.extend(sorted(uncovered))
            for u in sorted(uncovered):
                log["uncoverable_children"].append({
                    "static_idx": int(s_idx),
                    "dynamic_idx": int(u),
                    "reason": "no shared keyframe with static within max_keyframes",
                })

        log["groups"].append({
            "static_idx": int(s_idx),
            "children": sorted(int(c) for c in children),
            "iterations": iter_log,
        })

    return groups, uncoverable, log


# ══════════════════════════════════════════════════════════════════════════════
# Image rendering (multi-color highlight)
# ══════════════════════════════════════════════════════════════════════════════

def render_group_image(
    group: StaticGroup,
    nodes_by_idx: Dict[int, Dict],
    image_paths: List[str],
    obj_to_masks_by_str: Dict[str, List],
    save_path: str,
    equal_coloring: bool = False,
    fill_alpha: float = 0.35,
    contour_thickness: int = 3,
    small_area_px: Optional[int] = None,
    small_alpha: float = 0.20,
    adaptive_thickness: bool = False,
    max_adaptive_thickness: int = 3,
    tiny_area_px: Optional[int] = None,
) -> Optional[Dict[int, Tuple[str, Tuple[int, int, int]]]]:
    """
    Colored mask overlay 이미지 렌더/저장.

    equal_coloring=False (default, Step K/RED-centric):
        static_idx → RED, visible_dynamics → 순차 색 (BLUE/GREEN/…)
    equal_coloring=True  (Step J, 동등 취급):
        static + dynamics 모두 GROUP_PALETTE 순차 배정 (RED 특권 없음)

    Returns: {obj_idx: (color_name, RGB)}
    """
    s_node = nodes_by_idx.get(group.static_idx)
    if s_node is None:
        return None
    s_id = str(s_node.get("id", ""))

    if group.frame < 0 or group.frame >= len(image_paths):
        return None
    img_path = image_paths[group.frame]
    if not (img_path and os.path.exists(img_path)):
        return None
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    masks_colors: List[Tuple[np.ndarray, Tuple[int, int, int]]] = []
    color_mapping: Dict[int, Tuple[str, Tuple[int, int, int]]] = {}

    if equal_coloring:
        all_idxs = [int(group.static_idx)] + [int(x) for x in group.visible_dynamics]
        palette_i = 0
        for obj_idx in all_idxs:
            node = nodes_by_idx.get(obj_idx)
            if node is None:
                continue
            nid = str(node.get("id", ""))
            m = _mask_for_frame(nid, group.frame, obj_to_masks_by_str)
            if m is None:
                continue
            m = _resize_mask(m, h, w)
            color, color_name = GROUP_PALETTE[palette_i % len(GROUP_PALETTE)]
            palette_i += 1
            masks_colors.append((m, color))
            color_mapping[obj_idx] = (color_name, color)
        if int(group.static_idx) not in color_mapping:
            return None
    else:
        s_mask = _mask_for_frame(s_id, group.frame, obj_to_masks_by_str)
        if s_mask is None:
            return None
        s_mask = _resize_mask(s_mask, h, w)
        masks_colors.append((s_mask, RED_STATIC))
        color_mapping[int(group.static_idx)] = ("RED", RED_STATIC)

        for i, d_idx in enumerate(group.visible_dynamics):
            d_node = nodes_by_idx.get(d_idx)
            if d_node is None:
                continue
            d_id = str(d_node.get("id", ""))
            d_mask = _mask_for_frame(d_id, group.frame, obj_to_masks_by_str)
            if d_mask is None:
                continue
            d_mask = _resize_mask(d_mask, h, w)
            color, color_name = DYNAMIC_COLORS[i % len(DYNAMIC_COLORS)]
            masks_colors.append((d_mask, color))
            color_mapping[int(d_idx)] = (color_name, color)

    highlighted = _overlay_masks(
        img_rgb, masks_colors,
        alpha=fill_alpha,
        contour_thickness=contour_thickness,
        small_area_px=small_area_px,
        small_alpha=small_alpha,
        adaptive_thickness=adaptive_thickness,
        max_adaptive_thickness=max_adaptive_thickness,
        tiny_area_px=tiny_area_px,
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, cv2.cvtColor(highlighted, cv2.COLOR_RGB2BGR))
    return color_mapping


def render_unmatched_image(
    d_idx: int, frame: int,
    nodes_by_idx: Dict[int, Dict],
    image_paths: List[str],
    obj_to_masks_by_str: Dict[str, List],
    save_path: str,
) -> bool:
    """Unmatched dynamic (빨강) 단독 하이라이트."""
    d_node = nodes_by_idx.get(d_idx)
    if d_node is None:
        return False
    d_id = str(d_node.get("id", ""))
    if frame < 0 or frame >= len(image_paths):
        return False
    img_path = image_paths[frame]
    if not (img_path and os.path.exists(img_path)):
        return False
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return False
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    mask = _mask_for_frame(d_id, frame, obj_to_masks_by_str)
    if mask is None:
        return False
    mask = _resize_mask(mask, h, w)
    highlighted = _overlay_masks(img_rgb, [(mask, RED_STATIC)])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, cv2.cvtColor(highlighted, cv2.COLOR_RGB2BGR))
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Prompt builders
# ══════════════════════════════════════════════════════════════════════════════

_GUIDE_HEADER = """You are given image(s) of an indoor scene. Objects are highlighted
with distinct colored fills and outlines.

===== INSTRUCTIONS =====

A. LABEL TRUST
   Each object summary line includes either `label="..." (verified by vision,
   conf=...)` or `hypothesis_label="..." (VERIFY via image before using)`.
   - Verified labels are reliable; trust them as evidence.
   - Hypothesis labels are upstream guesses that may be wrong — visually
     verify before using; ignore the label entirely if it does not match
     the colored region.

B. DIRECTION / SOURCE-TARGET CONVENTION
   Every edge = source -relation-> target.
   SOURCE = child / lower / contained / mounted object.
   TARGET = parent / upper / container / base object.
     "cup on table"     : source=cup,  target=table
     "book in drawer"   : source=book, target=drawer
     "lamp above table" : source=lamp, target=table

C. ALL COLORED OBJECTS HAVE EQUAL STATUS
   There is no privileged object. Generate ALL meaningful spatial relations
   you can observe among the colored objects. Any colored object can be
   source or target. A single object CAN appear in multiple edges.

D. ONE RELATION PER DIRECTED PAIR
   For a given (source, target) pair, output AT MOST ONE edge — the single
   relation that truthfully describes their arrangement.

E. RELATION VOCABULARY
   Allowed relations: on, in, attached_to, against, above, under, near, with.
   Use both the image and the 3D bbox metadata together; rely on your
   visual judgment.

F. NO "none" OUTPUT
   If no meaningful relation exists for a pair, DO NOT include it.
   Unrelated pairs produce zero edges.

G. AVOID REDUNDANCY
   Skip a proposed edge if another more-specific edge already covers the
   same pair.
"""


_RELABEL_INSTRUCTION = """===== PROCESS IN STRICT ORDER =====

STEP 1 — RELABEL OBJECTS (do this FIRST):
  Fill the "objects" array first. For each colored object, look at the
  raw view at the marked location AND its 3D bbox metadata together,
  then derive the best concise English noun phrase (1-3 words, lowercase)
  describing what the object actually IS. Open vocabulary — do NOT
  restrict to any fixed class list. Ignore any upstream hypothesis_label
  that may appear in the metadata; judge from scratch using visual + 3D
  evidence. Include a confidence in [0.0, 1.0].

STEP 2 — EDGE INFERENCE (do this AFTER STEP 1):
  Use the labels you just assigned in STEP 1 as the IDENTITY of each
  colored object. Reason about spatial relations using image evidence
  + the 3D pairwise measurements provided below, then fill the "edges"
  array.

You will output BOTH STEP 1 and STEP 2 results in one JSON dict
(see OUTPUT below — "objects" key first, then "edges").
"""


def _combined_output_block(
    edge_schema_block: str,
    extra_relabel_note: str = "",
) -> str:
    """Output spec block for the combined relabel+edge response."""
    return f"""===== OUTPUT =====

Output ONE JSON dict with two keys, no other text:

{{
  "objects": [
    {{"idx": <int>, "best_label": "<noun phrase, lowercase>",
      "confidence": <float 0.0-1.0>,
      "reason": "<brief visual evidence>"}},
    ...
  ],
  "edges": [
{edge_schema_block}
  ]
}}

If no meaningful edges exist, set "edges": []. The "objects" array MUST
contain one entry per colored object listed above.{extra_relabel_note}
"""


_DUAL_IMAGE_GUIDE = """===== IMAGES =====

Images are sent as alternating (raw, overlay) PAIRS — for each scene view
you receive the raw photo FIRST, then the SAME photo with thin colored
CONTOURS around the target objects (same image, just an overlay added).
Same color across pairs = same object across views.

Use the raw view to verify the object's true color/texture/material/
identity AND to check whether the highlighted region is actually a
separate object or a fragment continuous with its surroundings (floor,
wall, neighboring object). Use the overlay to locate WHICH pixels are
the target.

The very faint inner tint and the colored contour are JUST visual guides
— do NOT call the object "red/blue/...". The object's true color is
whatever you see in the raw view of the same pair.

If a contour is hard to see (small object), trust the OBJECTS list and
the 3D metadata.
"""


# ──────────────────────────────────────────────────────────────────────────────
# Open-vocabulary edge prompts (V7_8_PHASE10_EDGE_OPEN_VOCAB=True에서 사용)
# 자유 phrase + confidence 점수. Closed vocab 임계는 reference로만 제공.
# ──────────────────────────────────────────────────────────────────────────────

_GUIDE_HEADER_OPEN_VOCAB = """You are given image(s) of an indoor scene. Objects are highlighted
with distinct colored fills and outlines.

===== INSTRUCTIONS (open-vocabulary) =====

A. LABEL TRUST
   Each object summary line includes either `label="..." (verified by vision,
   conf=...)` or `hypothesis_label="..." (VERIFY via image before using)`.
   - Verified labels are reliable; trust them as evidence.
   - Hypothesis labels are upstream guesses that may be wrong — visually
     verify before using; ignore the label entirely if it does not match
     the colored region.

B. DIRECTION / SOURCE-TARGET CONVENTION
   Every edge = source -relation-> target.
   SOURCE = child / lower / contained / mounted / dependent object.
   TARGET = parent / upper / container / base / supporting object.
     "cup on table"        : source=cup,  target=table
     "book in drawer"      : source=book, target=drawer
     "lamp above table"    : source=lamp, target=table
     "chair next to wall"  : source=chair, target=wall

C. RELATION VOCABULARY — OPEN
   Use ANY natural-language phrase that best describes the spatial /
   physical / functional relation. Single short phrase preferred (1-3
   words, lowercase, no trailing punctuation). The phrase must be
   SPECIFIC and INFORMATIVE about what the geometry shows. Do NOT use
   vague filler such as "related to" or non-spatial wording.

D. EVIDENCE — IMAGE AND 3D BBOX TOGETHER
   Use both the image and the 3D bbox metadata together; rely on your
   visual judgment.

E. CHAIN / TRANSITIVITY (still applies)
   If B physically rests on C and C rests on A, emit only "B on C" and
   "C on A" — do NOT also emit "B on A". Vertical phrases like "above" /
   "over" / "atop" are for free-standing alignment without a physical
   support chain (e.g., a chandelier above a table). If B is higher
   than A but shifted laterally outside A's vertical column, do NOT
   use "above"-type phrasing.

F. ONE RELATION PER DIRECTED PAIR
   For a given (source, target) pair, output AT MOST ONE edge — the
   single most accurate relation that describes their arrangement.

G. CONFIDENCE
   For every emitted edge, include a `confidence` in [0.0, 1.0]:
     0.9-1.0 : visually obvious, geometry confirms
     0.7-0.9 : reasonable evidence, minor ambiguity
     0.5-0.7 : plausible but not strongly supported (borderline)
     <0.5    : DO NOT EMIT — the edge will be filtered out.

H. AVOID REDUNDANCY
   If a more specific relation already covers the pair (e.g., a contact
   phrase already implies proximity), do not also emit a generic
   proximity-type edge. Most specific relation wins.
"""


def build_group_prompt(
    group: StaticGroup,
    color_mapping: Dict[int, Tuple[str, Tuple[int, int, int]]],
    nodes_by_idx: Dict[int, Dict],
    floor_z: float,
    ceiling_z: float,
    dual_image: bool = False,
    with_relabel: bool = False,
    extra_3d_only_objects: Optional[List[int]] = None,
) -> str:
    """Step J prompt — ALL colored objects are equal (no RED privilege).

    `extra_3d_only_objects`: ids of objects that belong to this anchor group
    by upstream geometric grouping but are NOT visible in any of the rendered
    keyframes. They are described from 3D bbox metadata only; the prompt
    instructs GPT to still infer their relations based on 3D evidence.
    """
    all_idxs = [int(group.static_idx)] + [int(x) for x in group.visible_dynamics]

    lines: List[str] = []
    valid_idxs: List[int] = []
    for o_idx in all_idxs:
        if o_idx not in color_mapping:
            continue
        name, _ = color_mapping[o_idx]
        node = nodes_by_idx.get(o_idx)
        if node is None:
            continue
        lines.append(f"  {name:<7}— {_obj_summary_line(node)}")
        valid_idxs.append(o_idx)

    extra_lines: List[str] = []
    extra_valid: List[int] = []
    for o_idx in (extra_3d_only_objects or []):
        if int(o_idx) in color_mapping:
            continue   # already image-backed
        node = nodes_by_idx.get(int(o_idx))
        if node is None:
            continue
        extra_lines.append(f"  3D-only — {_obj_summary_line(node)}")
        extra_valid.append(int(o_idx))

    room_line = (
        f"Room context: floor_z = {floor_z:.2f} m, ceiling_z = {ceiling_z:.2f} m "
        f"(room_height = {ceiling_z - floor_z:.2f} m)"
    )

    all_valid = valid_idxs + extra_valid
    allowed_list = ", ".join(
        (f"{color_mapping[i][0]}({i})" if i in color_mapping else f"3D-only({i})")
        for i in all_valid
    ) if all_valid else "(none)"
    idx_list = ", ".join(str(i) for i in all_valid) if all_valid else "(none)"

    image_block = (_DUAL_IMAGE_GUIDE + "\n") if dual_image else ""
    relabel_block = (_RELABEL_INSTRUCTION + "\n") if with_relabel else ""

    edge_schema_combined = (
        '    {"source_idx": <valid idx>,\n'
        '     "relation": "<on|in|attached_to|against|above|under|near|with>",\n'
        '     "target_idx": <valid idx, != source_idx>,\n'
        '     "reason": "image+3D evidence"},'
    )
    if with_relabel:
        output_block = _combined_output_block(edge_schema_combined)
    else:
        output_block = """===== OUTPUT =====

Output a FLAT JSON array. Each element is ONE edge.
- Any colored object can produce ZERO, ONE, or MULTIPLE edges.
- Each edge is evaluated INDEPENDENTLY.
- Prefer QUALITY over QUANTITY — list only meaningful edges.

JSON schema per edge:
  {"source_idx": <valid idx>,
    "relation": "<on|in|attached_to|against|above|under|near|with>",
    "target_idx": <valid idx, != source_idx>,
    "reason": "cite IMAGE evidence + 3D bbox verification"}

If NO meaningful edges exist, output an empty array: []

Output JSON array ONLY, no other text.
"""

    extra_3d_block = (
        f"""===== Objects (3D-only — not visible in this group's keyframes) =====

The following objects belong to this anchor group by upstream geometric
grouping but are NOT visible in any of the rendered keyframes. No image
evidence is available for them. Reason about their relations using ONLY
their 3D bbox metadata and the spatial relationship to the visible
colored objects above. They are still valid sources/targets for edges.

{chr(10).join(extra_lines)}

"""
        if extra_lines else ""
    )

    pairwise_block = _build_pairwise_geometry_block(all_valid, nodes_by_idx)

    return f"""{_GUIDE_HEADER}

{image_block}{relabel_block}===== CONTEXT: EQUAL-STATUS group inference =====

Every highlighted object has EQUAL status — there is no privileged
color. Evaluate spatial relations freely across ALL colored pairs.

===== OBJECTS (all colored objects are equal) =====

{chr(10).join(lines) if lines else "  (none)"}

{extra_3d_block}{room_line}

{pairwise_block}
Valid source_idx and target_idx values: {allowed_list}
Valid idx list: {idx_list}
Note: source_idx and target_idx must differ. A single idx CAN appear
in multiple edges (as source and/or target) — see rule C.

{output_block}"""


def build_red_centric_prompt(
    red_idx: int,
    color_mapping: Dict[int, Tuple[str, Tuple[int, int, int]]],
    nodes_by_idx: Dict[int, Dict],
    floor_z: float,
    ceiling_z: float,
    dual_image: bool = False,
    with_relabel: bool = False,
) -> str:
    """Step K — RED 중심 관계 추론 프롬프트.
    RED와 각 non-red 사이의 관계만 추론 (non-red끼리 X).
    3D centroid distance를 거리 기준으로 명시.
    """
    red_node = nodes_by_idx[red_idx]
    red_bm = red_node.get("bbox_min") or [0, 0, 0]
    red_bx = red_node.get("bbox_max") or [0, 0, 0]
    red_centroid = np.array([(red_bm[i] + red_bx[i]) / 2.0 for i in range(3)])

    non_red_ids = [k for k in color_mapping if k != red_idx]

    lines_red = f"  RED    — {_obj_summary_line(red_node)}"
    lines_other = []
    for d_idx in non_red_ids:
        if d_idx not in color_mapping:
            continue
        name, _ = color_mapping[d_idx]
        d_node = nodes_by_idx.get(d_idx)
        if d_node is None:
            continue
        d_bm = d_node.get("bbox_min") or [0, 0, 0]
        d_bx = d_node.get("bbox_max") or [0, 0, 0]
        d_centroid = np.array([(d_bm[i] + d_bx[i]) / 2.0 for i in range(3)])
        dist_3d = float(np.linalg.norm(red_centroid - d_centroid))
        xy_ov = _xy_overlap_ratio(red_node, d_node)
        z_ov  = _z_overlap_meters(red_node, d_node)
        gap   = _bbox_gap_3d_m(red_node, d_node)
        lines_other.append(
            f"  {name:<7}— {_obj_summary_line(d_node)}, "
            f"3D_dist_to_RED={dist_3d:.2f}m, "
            f"xy_overlap_with_RED={xy_ov:.2f}, "
            f"z_overlap={z_ov:+.2f}m, bbox_gap_to_RED={gap:.2f}m"
        )

    room_line = (
        f"Room context: floor_z = {floor_z:.2f} m, ceiling_z = {ceiling_z:.2f} m "
        f"(room_height = {ceiling_z - floor_z:.2f} m)"
    )

    non_red_ids_str = ", ".join(str(d) for d in non_red_ids) if non_red_ids else "(none)"

    image_block = (_DUAL_IMAGE_GUIDE + "\n") if dual_image else ""
    relabel_block = (_RELABEL_INSTRUCTION + "\n") if with_relabel else ""

    edge_schema_combined = (
        '    {"source_idx": <RED_idx or non-red_idx>,\n'
        '     "relation": "<on|in|attached_to|against|above|under|near|with>",\n'
        '     "target_idx": <non-red_idx or RED_idx, != source_idx>,\n'
        '     "reason": "cite 3D_dist + IMAGE evidence"},'
    )
    if with_relabel:
        output_block = _combined_output_block(
            edge_schema_combined,
            extra_relabel_note=(
                f"\nEvery edge MUST involve RED (idx={red_idx}) as source OR "
                "target."
            ),
        )
    else:
        output_block = f"""===== OUTPUT =====

Output a JSON array (empty [] is VALID and often correct).
Every edge MUST involve RED as source OR target.

JSON schema per edge:
  {{"source_idx": <RED_idx or non-red_idx>,
    "relation": "<on|in|attached_to|against|above|under|near|with>",
    "target_idx": <non-red_idx or RED_idx, != source_idx>,
    "reason": "cite 3D_dist + IMAGE evidence"}}

IMPORTANT:
  - Every edge MUST involve RED (idx={red_idx}) as source OR target.
  - ONE relation per (RED, non-red) pair.
  - Empty [] is expected when no strong relations exist.

Output JSON array ONLY, no other text.
"""

    return f"""{_GUIDE_HEADER}

{image_block}{relabel_block}===== CONTEXT: RED-CENTRIC relation inference =====

The RED object is the primary focus. Other colored objects are
candidates for a possible relation with RED. EVALUATE ONLY
(RED ↔ non-red) pairs — do NOT generate relations between two
non-red objects.

===== BE SELECTIVE — QUALITY OVER QUANTITY =====

Most RED objects yield only 0–2 valid edges, NOT one-per-candidate.
Do NOT force a relation onto every non-red candidate.
An empty array [] is a VALID and COMMON answer.

Use both the image and the 3D bbox metadata together; rely on your
visual judgment. When in doubt, skip rather than invent a relation.

===== DISTANCE / GEOMETRY NOTE =====

Each non-red line below carries perspective-INDEPENDENT pair-wise measures
versus RED, computed from the 3D bboxes (NOT from the image):

  3D_dist_to_RED       : 3D centroid distance (m). Image distance is
                         unreliable due to perspective; trust this instead.
  xy_overlap_with_RED  : fraction of the smaller XY footprint that lies
                         inside the other's XY footprint (0..1).
  z_overlap            : signed meters of vertical (z) overlap.
                         positive = z-ranges overlap, 0 = touching at one
                         z plane, negative = gap between z-ranges.
  bbox_gap_to_RED      : shortest 3D distance between the two bbox
                         surfaces (m). 0 if touching/overlapping.

===== OBJECTS =====

{lines_red}

Surrounding colored objects (sorted by 3D distance to RED):
{chr(10).join(lines_other) if lines_other else "  (none)"}

{room_line}

{output_block}"""


# ══════════════════════════════════════════════════════════════════════════════
# Open-vocab variants
# ══════════════════════════════════════════════════════════════════════════════

def build_group_prompt_open_vocab(
    group: StaticGroup,
    color_mapping: Dict[int, Tuple[str, Tuple[int, int, int]]],
    nodes_by_idx: Dict[int, Dict],
    floor_z: float,
    ceiling_z: float,
    dual_image: bool = False,
    with_relabel: bool = False,
    extra_3d_only_objects: Optional[List[int]] = None,
) -> str:
    """Step J open-vocab prompt — 자유 phrase + confidence.

    `extra_3d_only_objects`: ids of objects that belong to this anchor group
    by upstream geometric grouping but are NOT visible in any rendered
    keyframe. Described from 3D bbox metadata only; GPT may still emit
    edges involving them based on 3D evidence.
    """
    all_idxs = [int(group.static_idx)] + [int(x) for x in group.visible_dynamics]

    lines: List[str] = []
    valid_idxs: List[int] = []
    for o_idx in all_idxs:
        if o_idx not in color_mapping:
            continue
        name, _ = color_mapping[o_idx]
        node = nodes_by_idx.get(o_idx)
        if node is None:
            continue
        lines.append(f"  {name:<7}— {_obj_summary_line(node)}")
        valid_idxs.append(o_idx)

    extra_lines: List[str] = []
    extra_valid: List[int] = []
    for o_idx in (extra_3d_only_objects or []):
        if int(o_idx) in color_mapping:
            continue
        node = nodes_by_idx.get(int(o_idx))
        if node is None:
            continue
        extra_lines.append(f"  3D-only — {_obj_summary_line(node)}")
        extra_valid.append(int(o_idx))

    room_line = (
        f"Room context: floor_z = {floor_z:.2f} m, ceiling_z = {ceiling_z:.2f} m "
        f"(room_height = {ceiling_z - floor_z:.2f} m)"
    )
    all_valid = valid_idxs + extra_valid
    allowed_list = ", ".join(
        (f"{color_mapping[i][0]}({i})" if i in color_mapping else f"3D-only({i})")
        for i in all_valid
    ) if all_valid else "(none)"
    idx_list = ", ".join(str(i) for i in all_valid) if all_valid else "(none)"
    image_block = (_DUAL_IMAGE_GUIDE + "\n") if dual_image else ""
    relabel_block = (_RELABEL_INSTRUCTION + "\n") if with_relabel else ""

    edge_schema_combined = (
        '    {"source_idx": <valid idx>,\n'
        '     "target_idx": <valid idx, != source_idx>,\n'
        '     "relation":   "<free-form phrase, 1-3 words, lowercase>",\n'
        '     "confidence": <float in [0.0, 1.0]>,\n'
        '     "reason":     "cite IMAGE evidence + 3D bbox verification"},'
    )
    if with_relabel:
        output_block = _combined_output_block(
            edge_schema_combined,
            extra_relabel_note="\nDrop any edge with confidence below 0.5.",
        )
    else:
        output_block = """===== OUTPUT =====

Output a FLAT JSON array. Each element is ONE edge.

JSON schema per edge:
  {"source_idx": <valid idx>,
    "target_idx": <valid idx, != source_idx>,
    "relation":   "<free-form phrase, 1-3 words, lowercase>",
    "confidence": <float in [0.0, 1.0]>,
    "reason":     "cite IMAGE evidence + 3D bbox verification"}

Drop any edge with confidence below 0.5 (do not emit).
If NO meaningful edges exist, output an empty array: []

Output JSON array ONLY, no other text.
"""

    extra_3d_block = (
        f"""===== Objects (3D-only — not visible in this group's keyframes) =====

The following objects belong to this anchor group by upstream geometric
grouping but are NOT visible in any rendered keyframe. No image evidence
is available for them. Reason about their relations using ONLY their 3D
bbox metadata and the spatial relationship to the visible colored objects
above. They are still valid sources/targets for edges.

{chr(10).join(extra_lines)}

"""
        if extra_lines else ""
    )

    pairwise_block = _build_pairwise_geometry_block(all_valid, nodes_by_idx)

    return f"""{_GUIDE_HEADER_OPEN_VOCAB}

{image_block}{relabel_block}===== CONTEXT: EQUAL-STATUS group inference =====

Every highlighted object has EQUAL status — there is no privileged
color. Evaluate spatial relations freely across ALL colored pairs.

===== OBJECTS (all colored objects are equal) =====

{chr(10).join(lines) if lines else "  (none)"}

{extra_3d_block}{room_line}

{pairwise_block}
Valid source_idx and target_idx values: {allowed_list}
Valid idx list: {idx_list}
source_idx and target_idx must differ. A single idx CAN appear in multiple
edges (as source and/or target), but at most ONE edge per directed pair.

{output_block}"""


def build_red_centric_prompt_open_vocab(
    red_idx: int,
    color_mapping: Dict[int, Tuple[str, Tuple[int, int, int]]],
    nodes_by_idx: Dict[int, Dict],
    floor_z: float,
    ceiling_z: float,
    dual_image: bool = False,
    with_relabel: bool = False,
) -> str:
    """Step K-A open-vocab prompt — RED 중심 + 자유 phrase + confidence."""
    red_node = nodes_by_idx[red_idx]
    red_bm = red_node.get("bbox_min") or [0, 0, 0]
    red_bx = red_node.get("bbox_max") or [0, 0, 0]
    red_centroid = np.array([(red_bm[i] + red_bx[i]) / 2.0 for i in range(3)])

    non_red_ids = [k for k in color_mapping if k != red_idx]
    lines_red = f"  RED    — {_obj_summary_line(red_node)}"
    lines_other = []
    for d_idx in non_red_ids:
        if d_idx not in color_mapping:
            continue
        name, _ = color_mapping[d_idx]
        d_node = nodes_by_idx.get(d_idx)
        if d_node is None:
            continue
        d_bm = d_node.get("bbox_min") or [0, 0, 0]
        d_bx = d_node.get("bbox_max") or [0, 0, 0]
        d_centroid = np.array([(d_bm[i] + d_bx[i]) / 2.0 for i in range(3)])
        dist_3d = float(np.linalg.norm(red_centroid - d_centroid))
        xy_ov = _xy_overlap_ratio(red_node, d_node)
        z_ov  = _z_overlap_meters(red_node, d_node)
        gap   = _bbox_gap_3d_m(red_node, d_node)
        lines_other.append(
            f"  {name:<7}— {_obj_summary_line(d_node)}, "
            f"3D_dist_to_RED={dist_3d:.2f}m, "
            f"xy_overlap_with_RED={xy_ov:.2f}, "
            f"z_overlap={z_ov:+.2f}m, bbox_gap_to_RED={gap:.2f}m"
        )

    room_line = (
        f"Room context: floor_z = {floor_z:.2f} m, ceiling_z = {ceiling_z:.2f} m "
        f"(room_height = {ceiling_z - floor_z:.2f} m)"
    )
    image_block = (_DUAL_IMAGE_GUIDE + "\n") if dual_image else ""
    relabel_block = (_RELABEL_INSTRUCTION + "\n") if with_relabel else ""

    edge_schema_combined = (
        '    {"source_idx": <RED_idx or non-red_idx>,\n'
        '     "target_idx": <non-red_idx or RED_idx, != source_idx>,\n'
        '     "relation":   "<free-form phrase, 1-3 words, lowercase>",\n'
        '     "confidence": <float in [0.0, 1.0]>,\n'
        '     "reason":     "cite 3D_dist + IMAGE evidence"},'
    )
    if with_relabel:
        output_block = _combined_output_block(
            edge_schema_combined,
            extra_relabel_note=(
                f"\nEvery edge MUST involve RED (idx={red_idx}) as source OR "
                "target. Drop any edge with confidence below 0.5."
            ),
        )
    else:
        output_block = f"""===== OUTPUT =====

Output a JSON array (empty [] is VALID and often correct).
Every edge MUST involve RED (idx={red_idx}) as source OR target.
At most ONE edge per (RED, non-red) directed pair.

JSON schema per edge:
  {{"source_idx": <RED_idx or non-red_idx>,
    "target_idx": <non-red_idx or RED_idx, != source_idx>,
    "relation":   "<free-form phrase, 1-3 words, lowercase>",
    "confidence": <float in [0.0, 1.0]>,
    "reason":     "cite 3D_dist + IMAGE evidence"}}

Drop any edge with confidence below 0.5 (do not emit).

Output JSON array ONLY, no other text.
"""

    return f"""{_GUIDE_HEADER_OPEN_VOCAB}

{image_block}{relabel_block}===== CONTEXT: RED-CENTRIC relation inference =====

The RED object is the primary focus. EVALUATE ONLY (RED ↔ non-red) pairs.
Do NOT generate relations between two non-red objects.

===== BE SELECTIVE — QUALITY OVER QUANTITY =====

Most RED objects yield only 0–2 valid edges, NOT one-per-candidate.
An empty array [] is a VALID and COMMON answer.

Use both the image and the 3D bbox metadata together; rely on your
visual judgment. When in doubt, skip rather than invent a relation.

===== DISTANCE / GEOMETRY NOTE (per non-red line below) =====

Each non-red line carries perspective-INDEPENDENT pair-wise measures
versus RED, computed from the 3D bboxes (NOT from the image):

  3D_dist_to_RED       : 3D centroid distance (m). Image distance is
                         unreliable due to perspective; trust this instead.
  xy_overlap_with_RED  : fraction of the smaller XY footprint that lies
                         inside the other's XY footprint (0..1).
  z_overlap            : signed meters of vertical (z) overlap.
                         positive = z-ranges overlap, 0 = touching at one
                         z plane, negative = gap between z-ranges.
  bbox_gap_to_RED      : shortest 3D distance between the two bbox
                         surfaces (m). 0 if touching/overlapping.

===== OBJECTS =====

{lines_red}

Surrounding colored objects (sorted by 3D distance to RED):
{chr(10).join(lines_other) if lines_other else "  (none)"}

{room_line}

{output_block}"""


# ══════════════════════════════════════════════════════════════════════════════
# GPT vision query + response parse
# ══════════════════════════════════════════════════════════════════════════════

def _safe_json_extract(text: str) -> Any:
    """GPT 응답에서 JSON 추출 (code fence 제거)."""
    s = text.strip()
    if s.startswith("```"):
        s = s.split("```")[1]
        if s.startswith("json"):
            s = s[4:]
        s = s.strip()
    return json.loads(s)


def _save_response_text(save_path: str, content: str) -> None:
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(content)
    except Exception as e:
        logger.warning(f"response save failed: {e}")


def _gpt_query(
    client,
    prompt: str,
    image_path: Optional[Union[str, List[str]]],
    model: str,
    response_save_path: Optional[str] = None,
    max_tokens: int = 900,
    usage_label: str = "uncategorized",
) -> Optional[str]:
    """image_path: 단일 str 또는 List[str]. 여러 장이면 순서대로 GPT에 전송."""
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image_path is None:
        paths: List[str] = []
    elif isinstance(image_path, str):
        paths = [image_path]
    else:
        paths = [p for p in image_path if p]
    for p in paths:
        if p and os.path.exists(p):
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{_encode_image_b64(p)}"
                },
            })
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens,
            temperature=0.1,
        )
        text = resp.choices[0].message.content.strip()
        # Best-effort usage recording — never let tracking break inference.
        try:
            from mapping import api_usage as _api_usage
            usage = getattr(resp, "usage", None)
            if usage is not None:
                _api_usage.record(
                    model=model,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    label=usage_label,
                )
        except Exception:
            pass
        if response_save_path:
            _save_response_text(response_save_path, text)
        return text
    except Exception as e:
        logger.warning(f"GPT vision call failed: {e}")
        if response_save_path:
            _save_response_text(response_save_path, f"__API_ERROR__\n{e}")
        return None


def parse_combined_response(
    text: str,
    group: StaticGroup,
    valid_indices: Set[int],
    open_vocab: bool = False,
    conf_thresh: float = 0.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse a combined `{"objects": [...], "edges": [...]}` GPT response.

    Returns ``(edges, label_rows)`` reusing the existing per-shape parsers on
    the sub-payloads. Tolerates legacy flat-array responses (treated as edges,
    no labels).
    """
    if not text:
        return [], []
    try:
        parsed = _safe_json_extract(text)
    except Exception as e:
        logger.warning(f"combined response parse failed ({e}); raw: {text[:200]}")
        return [], []
    if isinstance(parsed, list):
        # Legacy flat-array shape: edges only, no labels.
        edges = parse_group_response(
            json.dumps(parsed), group,
            open_vocab=open_vocab, conf_thresh=conf_thresh,
        )
        return edges, []
    if not isinstance(parsed, dict):
        return [], []
    edge_payload = parsed.get("edges") or []
    obj_payload = parsed.get("objects") or []
    edges = parse_group_response(
        json.dumps(edge_payload), group,
        open_vocab=open_vocab, conf_thresh=conf_thresh,
    )
    labels = _parse_objects_payload(obj_payload, valid_indices)
    return edges, labels


def _parse_objects_payload(
    rows: Any,
    valid_indices: Set[int],
) -> List[Dict[str, Any]]:
    """Validate and normalize the 'objects' relabel rows."""
    if not isinstance(rows, list):
        return []
    out: List[Dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        try:
            idx = int(r.get("idx"))
        except (TypeError, ValueError):
            continue
        if idx not in valid_indices:
            continue
        label = str(r.get("best_label") or "").strip().lower()
        if not label:
            continue
        try:
            conf = float(r.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        out.append({
            "idx": idx,
            "best_label": label,
            "confidence": conf,
            "reason": str(r.get("reason") or "").strip(),
        })
    return out


def parse_group_response(
    text: str, group: StaticGroup,
    open_vocab: bool = False,
    conf_thresh: float = 0.0,
) -> List[Dict[str, Any]]:
    """Group 응답 → flat edge list. 한 source가 여러 번 등장 가능.

    open_vocab=False  : closed vocab (VALID_RELATIONS) 검증, none 제외.
    open_vocab=True   : 자유 phrase 허용, confidence 필드 파싱 + 임계 필터.

    Each returned entry:
      {"source_idx", "target_idx", "relation", "reason",
       "confidence" (open_vocab=True일 때만 유효)}
    """
    results: List[Dict[str, Any]] = []
    if not text:
        return results
    try:
        parsed = _safe_json_extract(text)
    except Exception as e:
        logger.warning(f"group response parse failed ({e}); raw: {text[:200]}")
        return results
    if not isinstance(parsed, list):
        return results

    all_colored = {int(group.static_idx)} | {int(d) for d in group.visible_dynamics}

    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        try:
            src_raw = entry.get("source_idx", entry.get("colored_idx"))
            src_idx = int(src_raw)
        except Exception:
            continue
        if src_idx not in all_colored:
            continue
        try:
            tgt_idx = int(entry.get("target_idx"))
        except Exception:
            continue
        if tgt_idx not in all_colored or tgt_idx == src_idx:
            logger.warning(
                f"Step J/K: invalid target_idx={entry.get('target_idx')} for "
                f"source={src_idx} in group s={group.static_idx} f={group.frame}"
            )
            continue

        rel_raw = str(entry.get("relation", "") or "").strip().lower()
        if not rel_raw or rel_raw == "none":
            continue
        if not open_vocab and rel_raw not in VALID_RELATIONS:
            continue

        # confidence (open-vocab에서만 의미; closed vocab에선 1.0으로 무시)
        conf_val: Optional[float] = None
        if "confidence" in entry:
            try:
                conf_val = float(entry.get("confidence"))
            except Exception:
                conf_val = None
        if open_vocab:
            conf = 1.0 if conf_val is None else conf_val
            if conf < conf_thresh:
                continue
        else:
            conf = 1.0  # closed vocab 모드는 conf 미사용

        reason = str(entry.get("reason", "") or "")
        results.append({
            "source_idx": src_idx,
            "target_idx": tgt_idx,
            "relation": rel_raw,
            "reason": reason,
            "confidence": conf,
        })
    return results


def parse_unmatched_response(
    text: str, candidate_ids: Set[int]
) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    try:
        parsed = _safe_json_extract(text)
    except Exception as e:
        logger.warning(f"unmatched response parse failed ({e}); raw: {text[:200]}")
        return None
    if not isinstance(parsed, dict):
        return None
    has_rel = bool(parsed.get("has_relation", False))
    if not has_rel:
        return {"has_relation": False, "reason": str(parsed.get("reason", ""))}
    try:
        o_idx = int(parsed.get("related_to_idx"))
    except Exception:
        return {"has_relation": False, "reason": "invalid related_to_idx"}
    if o_idx not in candidate_ids:
        return {"has_relation": False, "reason": "related_to_idx not in candidates"}
    rel = str(parsed.get("relation", "none") or "none").strip().lower()
    if rel not in VALID_RELATIONS or rel == "none":
        return {"has_relation": False, "reason": f"relation={rel}"}
    reason = str(parsed.get("reason", "") or "")
    return {
        "has_relation": True,
        "related_to_idx": o_idx,
        "relation": rel,
        "reason": reason,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Unmatched — closest candidates
# ══════════════════════════════════════════════════════════════════════════════

def _centroid(node: Dict) -> Optional[np.ndarray]:
    bm, bx = node.get("bbox_min"), node.get("bbox_max")
    if not bm or not bx:
        return None
    return np.array([(bm[i] + bx[i]) / 2.0 for i in range(3)], dtype=np.float64)


def closest_candidates(
    target_idx: int,
    nodes: List[Dict],
    n: int = 8,
    background_labels: Optional[Set[str]] = None,
) -> List[Dict]:
    """3D centroid 거리 순 N개 (자기 자신 + 배경 라벨 제외)."""
    if background_labels is None:
        background_labels = {"floor", "wall", "ceiling", "shower floor"}
    by_idx = {n_["index"]: n_ for n_ in nodes}
    t = by_idx.get(target_idx)
    if t is None:
        return []
    t_c = _centroid(t)
    if t_c is None:
        return []
    cands: List[Tuple[float, Dict]] = []
    for other in nodes:
        if other["index"] == target_idx:
            continue
        lbl = (other.get("clip_label") or "").strip().lower()
        if lbl in background_labels:
            continue
        o_c = _centroid(other)
        if o_c is None:
            continue
        dist = float(np.linalg.norm(t_c - o_c))
        cands.append((dist, other))
    cands.sort(key=lambda x: x[0])
    return [{"dist": d, "node": n_} for d, n_ in cands[:n]]


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator
# ══════════════════════════════════════════════════════════════════════════════

SYMMETRIC_RELATIONS = {"against", "near", "with"}


def _dedup_edges(edges: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """두 단계 중복 제거:
       1) (source, target, relation) 완전 동일 중복
       2) symmetric 관계 (near/against/with) — (A,r,B) ≡ (B,r,A)
    """
    seen_exact: Set[Tuple[int, int, str]] = set()
    seen_sym: Set[Tuple[int, int, str]] = set()
    kept: List[Dict] = []
    dropped: List[Dict] = []
    for e in edges:
        rel = e.get("relation", "")
        src = int(e.get("source"))
        tgt = int(e.get("target"))
        # 규칙 1: exact duplicate
        if (src, tgt, rel) in seen_exact:
            dropped.append(e)
            continue
        # 규칙 2: symmetric invariant
        if rel in SYMMETRIC_RELATIONS:
            sym_key = (min(src, tgt), max(src, tgt), rel)
            if sym_key in seen_sym:
                dropped.append(e)
                continue
            seen_sym.add(sym_key)
        seen_exact.add((src, tgt, rel))
        kept.append(e)
    return kept, dropped


# Backwards-compat alias
_dedup_symmetric = _dedup_edges


# ══════════════════════════════════════════════════════════════════════════════
# Open-vocab canonical clustering + dedup (V7_8_PHASE10_EDGE_OPEN_VOCAB)
# ══════════════════════════════════════════════════════════════════════════════

def _canonicalize_relation_phrases_gpt(
    phrases: List[str],
    client,
    model: str,
    response_save_path: Optional[str] = None,
) -> Dict[str, Tuple[str, bool]]:
    """Scene 단위로 unique phrase 모아 GPT에 한 번 보내고 canonical 클러스터링.

    Returns: {original_phrase_lower: (canonical_label, is_symmetric)}
    실패 시 빈 dict 반환 (호출자가 fallback으로 phrase=canonical, asymmetric 처리).
    """
    uniq = sorted({p.strip().lower() for p in phrases if p and p.strip()})
    if not uniq:
        return {}

    prompt = f"""You are clustering English spatial-relation phrases by meaning.

Phrases:
{json.dumps(uniq, ensure_ascii=False)}

Task:
1. Group phrases that mean essentially the SAME spatial relation.
2. For each cluster, give:
   - "canonical": the shortest most-standard phrase (lowercase, 1-3 words)
   - "members": all phrases in this cluster (verbatim, lowercase)
   - "symmetric": true if (A relation B) ≡ (B relation A), else false
                  (e.g. "near"=true, "next to"=true, "on"=false, "above"=false,
                   "leans against"=false, "facing"=true if mutual, else false)

Rules:
- A phrase belongs to exactly ONE cluster.
- Every input phrase MUST appear in some cluster's "members".
- Be conservative: only merge phrases that truly share meaning. Different
  contact directions (on vs under, above vs below) are NOT the same.

Output JSON array ONLY:
[
  {{"canonical": "near", "members": ["near", "close to", "next to"], "symmetric": true}},
  {{"canonical": "on",   "members": ["on", "atop", "rests on"],      "symmetric": false}},
  ...
]
"""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You output valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=1200,
        )
        try:
            from mapping import api_usage as _api_usage
            usage = getattr(resp, "usage", None)
            if usage is not None:
                _api_usage.record(
                    model=model,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    label="canonicalize",
                )
        except Exception:
            pass
        text = resp.choices[0].message.content.strip()
        if response_save_path:
            _save_response_text(response_save_path, text)
    except Exception as e:
        logger.warning(f"[v7_8] canonical clustering GPT call failed: {e}")
        if response_save_path:
            _save_response_text(response_save_path, f"__API_ERROR__\n{e}")
        return {}

    try:
        parsed = _safe_json_extract(text)
    except Exception as e:
        logger.warning(f"[v7_8] canonical clustering parse failed: {e}; raw: {text[:200]}")
        return {}
    if not isinstance(parsed, list):
        return {}

    mapping: Dict[str, Tuple[str, bool]] = {}
    for cluster in parsed:
        if not isinstance(cluster, dict):
            continue
        canonical = str(cluster.get("canonical", "") or "").strip().lower()
        symmetric = bool(cluster.get("symmetric", False))
        members = cluster.get("members", []) or []
        if not canonical or not isinstance(members, list):
            continue
        for m in members:
            mp = str(m or "").strip().lower()
            if mp:
                mapping[mp] = (canonical, symmetric)

    # 누락된 phrase는 자기 자신 = canonical, asymmetric default
    for p in uniq:
        mapping.setdefault(p, (p, False))
    return mapping


def _dedup_edges_open_vocab(
    edges: List[Dict],
    canonical_map: Dict[str, Tuple[str, bool]],
    one_per_pair: bool,
) -> Tuple[List[Dict], List[Dict]]:
    """Open-vocab edge 중복 제거.

    1) 각 edge의 relation을 canonical로 normalize → 결과를 'canonical_relation'에 저장.
    2) Exact dedup: (src, tgt, canonical) 중복 → 최고 confidence keep.
    3) Symmetric invariant: canonical이 symmetric이면 (A,B) ≡ (B,A) → 최고 conf keep.
    4) one_per_pair=True: (src, tgt) directed pair에 다른 canonical 여러 개면
       최고 confidence 1개만 keep.
    """
    enriched: List[Dict] = []
    for e in edges:
        rel_raw = str(e.get("relation", "") or "").strip().lower()
        canonical, symmetric = canonical_map.get(rel_raw, (rel_raw, False))
        ee = dict(e)
        ee["relation"] = rel_raw
        ee["canonical_relation"] = canonical
        ee["is_symmetric"] = bool(symmetric)
        if "confidence" not in ee or ee.get("confidence") is None:
            ee["confidence"] = 1.0
        enriched.append(ee)

    # Step 2 & 3: exact + symmetric dedup, keep highest conf
    by_key: Dict[Tuple[int, int, str], Dict] = {}
    sym_keep: Dict[Tuple[int, int, str], Tuple[int, int]] = {}  # canonical key → (src,tgt) of kept
    dropped: List[Dict] = []

    for ee in enriched:
        src = int(ee["source_idx"]) if "source_idx" in ee else int(ee["source"])
        tgt = int(ee["target_idx"]) if "target_idx" in ee else int(ee["target"])
        canon = ee["canonical_relation"]
        sym = ee["is_symmetric"]
        conf = float(ee.get("confidence", 1.0) or 1.0)

        # exact key
        ek = (src, tgt, canon)
        if ek in by_key:
            # 같은 (src,tgt,canon) 두 번 → 최고 conf만
            if conf > float(by_key[ek].get("confidence", 1.0) or 1.0):
                dropped.append(by_key[ek])
                by_key[ek] = ee
            else:
                dropped.append(ee)
            continue

        # symmetric key
        if sym:
            sk = (min(src, tgt), max(src, tgt), canon)
            existing_pair = sym_keep.get(sk)
            if existing_pair is not None:
                ek_prev = (existing_pair[0], existing_pair[1], canon)
                prev = by_key.get(ek_prev)
                if prev is not None:
                    if conf > float(prev.get("confidence", 1.0) or 1.0):
                        dropped.append(prev)
                        del by_key[ek_prev]
                        by_key[ek] = ee
                        sym_keep[sk] = (src, tgt)
                    else:
                        dropped.append(ee)
                    continue

            sym_keep[sk] = (src, tgt)

        by_key[ek] = ee

    kept = list(by_key.values())

    # Step 4: one_per_pair — (src, tgt) directed pair에 canonical 여러 개면 최고 conf만
    if one_per_pair:
        per_pair: Dict[Tuple[int, int], Dict] = {}
        for ee in kept:
            src = int(ee["source_idx"]) if "source_idx" in ee else int(ee["source"])
            tgt = int(ee["target_idx"]) if "target_idx" in ee else int(ee["target"])
            pk = (src, tgt)
            existing = per_pair.get(pk)
            if existing is None:
                per_pair[pk] = ee
            else:
                if float(ee.get("confidence", 1.0)) > float(existing.get("confidence", 1.0)):
                    dropped.append(existing)
                    per_pair[pk] = ee
                else:
                    dropped.append(ee)
        kept = list(per_pair.values())

    return kept, dropped


def infer_semantic_edges(
    nodes: List[Dict],
    rough_children: Dict[int, List[int]],
    rough_related: Dict[int, Optional[int]],
    obj_to_masks: Optional[Dict],
    image_paths: List[str],
    floor_z: float,
    ceiling_z: float,
    save_dir: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
    max_keyframes_per_group: int = 3,
    nearby_n_for_solo: int = 6,
    unmatched_closest_n: int = 8,
    background_labels: Optional[Set[str]] = None,
    save_responses: bool = True,
) -> Dict[str, Any]:
    """
    Step I/J/K — 전 과정 실행.

    변경사항 (v4):
    - Solo static도 주변 visible 객체 포함해 StaticGroup 처리
    - Step J: 그룹 내 모든 객체 간 자유 pairwise (target_idx로 어떤 colored 든 지목)
    - Symmetric (against/near/with) 쌍 dedup
    """
    from openai import OpenAI

    if background_labels is None:
        background_labels = {"floor", "wall", "ceiling", "shower floor"}

    obj_to_masks_by_str = _normalize_obj_to_masks(obj_to_masks)
    by_idx = {n["index"]: n for n in nodes}

    keyframe_dir = os.path.join(save_dir, "keyframe_selection") if save_dir else None
    response_dir = os.path.join(save_dir, "semantic_edges") if save_dir else None
    if keyframe_dir:
        os.makedirs(keyframe_dir, exist_ok=True)
    if save_responses and response_dir:
        os.makedirs(response_dir, exist_ok=True)

    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    # ── Step I ────────────────────────────────────────────────────────────
    groups, uncoverable, sel_log = select_keyframes(
        nodes, rough_children, obj_to_masks_by_str,
        max_keyframes_per_group=max_keyframes_per_group,
        nearby_n_for_solo=nearby_n_for_solo,
        background_labels=background_labels,
    )
    n_with_children = sum(
        1 for g in groups if g.static_idx in rough_children
        and rough_children[g.static_idx]
    )
    n_solo = len(groups) - n_with_children
    logger.info(
        f"Keyframes: {len(groups)} total groups "
        f"(children-based {n_with_children} + solo-with-nearby {n_solo}), "
        f"{len(uncoverable)} uncoverable children → Step K"
    )

    # ── Step I 디버그 이미지 렌더 ────────────────────────────────────────
    group_images: Dict[Tuple[int, int], Tuple[str, Dict]] = {}
    for grp in groups:
        tag = "_".join(str(d) for d in grp.visible_dynamics)
        has_children = bool(rough_children.get(grp.static_idx))
        prefix = "group" if has_children else "solo"
        fname = (
            f"{prefix}_s{grp.static_idx}_f{grp.frame}_d{tag}.jpg"
            if tag else
            f"{prefix}_s{grp.static_idx}_f{grp.frame}.jpg"
        )
        if keyframe_dir:
            img_save = os.path.join(keyframe_dir, fname)
            color_mapping = render_group_image(
                grp, by_idx, image_paths, obj_to_masks_by_str, img_save,
                equal_coloring=True,
            )
            if color_mapping is not None:
                group_images[(grp.static_idx, grp.frame)] = (img_save, color_mapping)

    # ── Step K 대상 = H 매칭 없음 + I 커버 실패
    unmatched_from_H = [
        d["index"] for d in nodes
        if d.get("object_type") == "dynamic"
        and rough_related.get(d["index"]) is None
    ]
    unmatched_all = sorted(set(unmatched_from_H) | set(uncoverable))

    # ── Step J ────────────────────────────────────────────────────────────
    edges: List[Dict] = []
    none_filtered: List[Dict] = []

    for grp in groups:
        if not grp.visible_dynamics:
            continue
        key = (grp.static_idx, grp.frame)
        entry = group_images.get(key)
        if entry is None:
            logger.warning(
                f"Step J skip: group s={grp.static_idx} f={grp.frame} "
                f"— image render failed"
            )
            continue
        img_save, color_mapping = entry

        prompt = build_group_prompt(
            grp, color_mapping, by_idx, floor_z, ceiling_z
        )
        resp_path = None
        if save_responses and response_dir:
            resp_path = os.path.join(
                response_dir,
                f"response_group_s{grp.static_idx}_f{grp.frame}.txt",
            )
        reply = _gpt_query(
            client, prompt, img_save, model,
            response_save_path=resp_path,
        )
        parsed_entries = parse_group_response(reply or "", grp)
        logger.info(
            f"Step J: group s={grp.static_idx} f={grp.frame} → "
            f"{len(parsed_entries)} responses for {len(grp.visible_dynamics)} non-red"
        )
        for entry in parsed_entries:
            rel = entry["relation"]
            src = entry["source_idx"]
            tgt = entry["target_idx"]
            if rel == "none":
                none_filtered.append({
                    "source": src, "target": tgt,
                    "rough_related": (rough_related.get(src) == grp.static_idx),
                    "reason_for_none": entry["reason"],
                    "frame_used": grp.frame,
                })
                continue
            s_node = by_idx.get(src)
            t_node = by_idx.get(tgt)
            if s_node is None or t_node is None:
                continue
            edges.append({
                "source": src,
                "target": tgt,
                "relation": rel,
                "source_label": s_node.get("clip_label"),
                "target_label": t_node.get("clip_label"),
                "source_type": s_node.get("object_type"),
                "target_type": t_node.get("object_type"),
                "frame_used": grp.frame,
                "source_pass": "static_group",
                "reason": entry["reason"],
            })

    # ── Step K (Solo 로직으로 통일) ─────────────────────────────────────
    # Unmatched dynamic도 자기 frame의 visible 객체들 다색 하이라이트 → Step J 동일 처리
    unmatched_resolved: List[Dict] = []
    unmatched_no_relation: List[Dict] = []

    for d_idx in unmatched_all:
        d_node = by_idx.get(d_idx)
        if d_node is None:
            continue
        d_topk = list(d_node.get("clip_topk_frames") or [])
        d_frames = _frames_with_mask(str(d_node.get("id", "")), obj_to_masks_by_str)
        if d_topk:
            frame = int(d_topk[0])
        elif d_frames:
            frame = int(next(iter(d_frames)))
        else:
            unmatched_no_relation.append({
                "dynamic_idx": d_idx, "reason": "no visible frame",
            })
            continue

        # Frame의 visible 객체 중 d 자신·배경 제외하고 거리순 max 8
        nearby = _select_nearby_visible(
            d_node, frame, nodes, obj_to_masks_by_str,
            background_labels, nearby_n_for_solo,
        )
        if not nearby:
            unmatched_no_relation.append({
                "dynamic_idx": d_idx, "frame": frame,
                "reason": "no colored candidates visible in frame",
            })
            continue

        grp = StaticGroup(
            static_idx=int(d_idx), frame=int(frame),
            visible_dynamics=list(nearby),
        )
        img_save = None
        if keyframe_dir:
            tag = "_".join(str(x) for x in nearby)
            img_save = os.path.join(
                keyframe_dir,
                f"unmatched_d{d_idx}_f{frame}_d{tag}.jpg" if tag
                else f"unmatched_d{d_idx}_f{frame}.jpg"
            )
            color_mapping = render_group_image(
                grp, by_idx, image_paths, obj_to_masks_by_str, img_save
            )
            if color_mapping is None:
                img_save = None

        if img_save is None:
            unmatched_no_relation.append({
                "dynamic_idx": d_idx, "frame": frame,
                "reason": "image render failed",
            })
            continue

        prompt = build_red_centric_prompt(
            d_idx, color_mapping, by_idx, floor_z, ceiling_z
        )
        resp_path = None
        if save_responses and response_dir:
            resp_path = os.path.join(
                response_dir, f"response_unmatched_d{d_idx}_f{frame}.txt"
            )
        reply = _gpt_query(
            client, prompt, img_save, model,
            response_save_path=resp_path,
        )
        parsed_entries = parse_group_response(reply or "", grp)
        logger.info(
            f"Step K: unmatched d={d_idx} f={frame} → "
            f"{len(parsed_entries)} edges with {len(nearby)} colored"
        )
        if not parsed_entries:
            unmatched_no_relation.append({
                "dynamic_idx": d_idx, "frame": frame,
                "reason": "no meaningful edges",
            })
            continue

        d_has_edge = False
        for entry in parsed_entries:
            rel = entry["relation"]
            src = entry["source_idx"]
            tgt = entry["target_idx"]
            if rel == "none":
                continue
            # RED-centric: 하나는 반드시 d_idx
            if src != d_idx and tgt != d_idx:
                continue
            s_node = by_idx.get(src)
            t_node = by_idx.get(tgt)
            if s_node is None or t_node is None:
                continue
            edges.append({
                "source": src,
                "target": tgt,
                "relation": rel,
                "source_label": s_node.get("clip_label"),
                "target_label": t_node.get("clip_label"),
                "source_type": s_node.get("object_type"),
                "target_type": t_node.get("object_type"),
                "frame_used": int(frame),
                "source_pass": "unmatched",
                "reason": entry["reason"],
            })
            d_has_edge = True

        if d_has_edge:
            unmatched_resolved.append({
                "dynamic_idx": d_idx, "frame": frame,
                "edges_generated": len([e for e in parsed_entries if e["source_idx"] == d_idx]),
            })

    # ── Exact + Symmetric dedup ──────────────────────────────────────────
    edges_before_dedup = len(edges)
    edges, deduped_out = _dedup_edges(edges)
    logger.info(
        f"Edge dedup: {edges_before_dedup} → {len(edges)} "
        f"(dropped {len(deduped_out)} duplicates — exact or symmetric-pair)"
    )

    # ── Selection log 저장 ───────────────────────────────────────────────
    if keyframe_dir:
        log_path = os.path.join(keyframe_dir, "selection_log.json")
        full_log = dict(sel_log)
        full_log["unmatched_from_H"] = sorted(unmatched_from_H)
        full_log["unmatched_all"] = list(unmatched_all)
        full_log["unmatched_resolved"] = unmatched_resolved
        full_log["unmatched_no_relation"] = unmatched_no_relation
        full_log["symmetric_deduped_out"] = deduped_out
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(full_log, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"selection_log save failed: {e}")

    logger.info(
        f"Semantic edges final: {len(edges)} total, "
        f"none_filtered={len(none_filtered)}, "
        f"unmatched_no_relation={len(unmatched_no_relation)}, "
        f"symmetric_dedup_dropped={len(deduped_out)}"
    )

    return {
        "edges": edges,
        "none_filtered": none_filtered,
        "unmatched_resolved": unmatched_resolved,
        "unmatched_no_relation": unmatched_no_relation,
        "symmetric_deduped_out": deduped_out,
        "selection_log": sel_log,
    }


# ════════════════════════════════════════════════════════════════════════════
# Relabel pre-pass — open-vocab object naming using mask + 3D meta together
# ════════════════════════════════════════════════════════════════════════════

def build_relabel_prompt(
    color_mapping: Dict[int, Tuple[str, Tuple[int, int, int]]],
    nodes_by_idx: Dict[int, Dict],
    floor_z: float,
    ceiling_z: float,
    n_views: int,
) -> str:
    """Open-vocab relabel prompt for one group's image(s).

    Same template for Stage-1 multi-view and Stage-2 single-view; only the
    view intro line differs based on `n_views`.
    """
    if n_views > 1:
        view_intro = (
            f"You are looking at {n_views} views of an indoor scene. The same "
            f"target objects are highlighted with the same colored fill and "
            f"outline across all views — same color = same object."
        )
    else:
        view_intro = (
            "You are looking at one view of an indoor scene. Several target "
            "objects are highlighted with distinct colored fills and outlines."
        )

    obj_lines: List[str] = []
    for idx, (color_name, _rgb) in color_mapping.items():
        node = nodes_by_idx.get(int(idx))
        if node is None:
            continue
        obj_lines.append(f"  {color_name:<8}: {_obj_summary_line(node)}")

    return f"""{view_intro}

For EACH colored object below, return the most accurate concise English noun
phrase (1-3 words, lowercase) describing what the object IS. Use the image(s)
and the 3D bbox metadata together; rely on your visual judgment. Open
vocabulary — do NOT restrict to any fixed class list. Ignore the upstream
hypothesis_label and judge from scratch.

Room context: floor_z = {floor_z:.2f} m, ceiling_z = {ceiling_z:.2f} m
(room_height = {ceiling_z - floor_z:.2f} m).

Objects:
{chr(10).join(obj_lines)}

Output JSON only — no other text:
{{
  "objects": [
    {{"idx": <int>, "best_label": "<noun phrase, lowercase>",
      "confidence": <float 0.0-1.0>,
      "reason": "<brief visual evidence>"}},
    ...
  ]
}}
"""


def parse_relabel_response(
    reply: str,
    valid_indices: Set[int],
) -> List[Dict[str, Any]]:
    """Return [{idx, best_label, confidence, reason}, ...] for known indices.

    Strips markdown fences and bad rows; tolerates partial output.
    """
    if not reply:
        return []
    s = reply.strip()
    if s.startswith("```"):
        s = s.strip("`").strip()
        if s.lower().startswith("json"):
            s = s[4:].strip()
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end < start:
        return []
    try:
        parsed = json.loads(s[start:end + 1])
    except json.JSONDecodeError:
        return []
    rows = parsed.get("objects") if isinstance(parsed, dict) else None
    if not isinstance(rows, list):
        return []
    out: List[Dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        try:
            idx = int(r.get("idx"))
        except (TypeError, ValueError):
            continue
        if idx not in valid_indices:
            continue
        label = str(r.get("best_label") or "").strip().lower()
        if not label:
            continue
        try:
            conf = float(r.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        out.append({
            "idx": idx,
            "best_label": label,
            "confidence": conf,
            "reason": str(r.get("reason") or "").strip(),
        })
    return out



