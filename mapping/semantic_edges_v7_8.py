"""
mapping/semantic_edges_v7_8.py
==============================
v7_8 keyframe selection + spatial-grouping based edge inference.

Design (Phase 10 / Step I-K)
----------------------------
**Step 0** — keyframe-level validity cut:
   ``filter_action == "remove"`` nodes were already dropped from ``nodes`` upstream
   by ``_apply_remove``. Here we only additionally cut (a) nodes with empty
   frames_with_mask, and (b) nodes with empty eff_topk (= clip_topk_frames ∩
   frames_with_mask). ``rough_children`` / ``rough_related`` are synced with the
   same criterion.

**Stage 1** (anchor + children groups) — ``_select_keyframes_for_anchor``:
   Set-cover greedy on each anchor's ``eff_topk`` pool.
   Per-iter priority: (children covered desc) -> (anchor rank asc, i.e. anchor more
   visible) -> (frame id asc). Cap = ``max_keyframes_per_group``. Early exit when
   ``uncovered == ∅``.
   Children not covered by the pool are NOT made up with extra frames — they flow
   into ``stage1_carryover`` and are handled by Stage 2.

**Stage 2** (remaining objects) — ``select_orphan_groups_v7_8``:
   Input = (objects not in any Stage 1 group) ∪ (Stage 1 carryover children).
   For each seed, compute spatial neighbors (bbox_gap <= adaptive_radius, excluding
   background). Then a single global set-cover via
   ``_select_global_orphan_keyframes`` picks shared keyframes across the entire
   orphan pool. Edge groups are formed per (frame, seed) x visible neighbors.
   Seeds left uncovered within the set-cover cap fall back to 3D-only metadata
   inference.

No edits to v7_7 modules (`semantic_edges.py`, `classify_objects_v7_7.py`).
v7_8 only impact.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import numpy as np

from mapping import config as cfg
from mapping.semantic_edges import (
    StaticGroup,
    GROUP_PALETTE,
    RED_STATIC,
    DYNAMIC_COLORS,
    _normalize_obj_to_masks,
    _frames_with_mask,
    _mask_for_frame,
    _resize_mask,
    _overlay_masks,
    _obj_summary_line,
    render_group_image,
    build_group_prompt,
    build_red_centric_prompt,
    build_group_prompt_open_vocab,
    build_red_centric_prompt_open_vocab,
    _gpt_query,
    parse_group_response,
    parse_combined_response,
    _dedup_edges,
    _dedup_edges_open_vocab,
    _canonicalize_relation_phrases_gpt,
)

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# Helpers — bbox geometry
# ════════════════════════════════════════════════════════════════════════════

def _bbox_minmax(node: Dict) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    bm, bx = node.get("bbox_min"), node.get("bbox_max")
    if not bm or not bx:
        return None
    return np.asarray(bm, dtype=np.float64), np.asarray(bx, dtype=np.float64)


def _bbox_diag(node: Dict) -> float:
    """bbox 대각선 길이 (m). XY 는 bbox, Z 는 robust pcd percentile.
    bbox 없으면 0."""
    bb = _bbox_minmax(node)
    if bb is None:
        return 0.0
    bm, bx = bb
    from mapping.static_classifier import get_z_extent
    z_lo, z_hi = get_z_extent(node)
    dx = float(bx[0] - bm[0])
    dy = float(bx[1] - bm[1])
    dz = float(z_hi - z_lo)
    return float((dx * dx + dy * dy + dz * dz) ** 0.5)


def _bbox_gap(a: Dict, b: Dict) -> float:
    """
    Bbox-to-bbox 최단 axial gap (m). XY 는 bbox, Z 는 robust pcd percentile.
    겹치거나 닿으면 0. 둘 중 하나라도 bbox 없으면 inf.
    """
    aa = _bbox_minmax(a)
    bb = _bbox_minmax(b)
    if aa is None or bb is None:
        return float("inf")
    am, ax = aa
    bm, bx = bb
    from mapping.static_classifier import get_z_extent
    az_min, az_max = get_z_extent(a)
    bz_min, bz_max = get_z_extent(b)
    gap_x = max(0.0, max(am[0] - bx[0], bm[0] - ax[0]))
    gap_y = max(0.0, max(am[1] - bx[1], bm[1] - ax[1]))
    gap_z = max(0.0, max(az_min - bz_max, bz_min - az_max))
    return float((gap_x ** 2 + gap_y ** 2 + gap_z ** 2) ** 0.5)


def _adaptive_radius(node: Dict) -> float:
    """객체 크기에 따른 검색 반경 (m). MIN ≤ SCALE × diag ≤ MAX."""
    diag = _bbox_diag(node)
    return float(np.clip(
        cfg.V7_8_PHASE10_SOLO_RADIUS_SCALE * diag,
        cfg.V7_8_PHASE10_SOLO_RADIUS_MIN,
        cfg.V7_8_PHASE10_SOLO_RADIUS_MAX,
    ))


def _surface_class(
    node: Dict,
    floor_z: Optional[float],
    ceiling_z: Optional[float],
) -> Optional[str]:
    """Geometric surface-mounted classification.

    Returns one of:
      - "ceiling" : object's z_max is near the ceiling
      - "floor"   : object's z_min is near the floor AND it is thin in z
                    (rug / mat / doormat — chair excluded since dz > 5cm)
      - "wall"    : one horizontal axis is thin AND object is elevated
      - None      : free-standing (chair / table / book on table / etc.)

    Pure geometric: no label parsing. Used by the candidate filter to drop
    cross-surface pairs (e.g., wall-mounted blinds vs ceiling light) when
    `cfg.V7_8_PHASE10_SURFACE_FILTER_ENABLED = True`.
    """
    if floor_z is None or ceiling_z is None:
        return None
    bm = node.get("bbox_min")
    bx = node.get("bbox_max")
    if not bm or not bx:
        return None
    from mapping.static_classifier import get_z_extent
    z_min, z_max = get_z_extent(node)
    dx = float(bx[0] - bm[0])
    dy = float(bx[1] - bm[1])
    dz = float(z_max - z_min)

    # Ceiling: z_max near ceiling AND short (thin attachment, not floor-to-ceiling
    # blinds). Excludes blinds/curtains that reach the ceiling.
    if (z_max >= float(ceiling_z) - cfg.V7_8_PHASE10_CEILING_NEAR_M
            and dz < cfg.V7_8_PHASE10_CEILING_MAX_DZ_M):
        return "ceiling"
    # Floor: z_min near floor AND thin (rug/mat). Excludes chairs (dz > 5cm).
    if (z_min <= float(floor_z) + cfg.V7_8_PHASE10_FLOOR_NEAR_M
            and dz < cfg.V7_8_PHASE10_FLOOR_THIN_DZ_M):
        return "floor"
    # Wall: one xy axis very thin AND tall AND elevated above floor.
    # Excludes thin-but-short objects like books lying on tables.
    if (min(dx, dy) < cfg.V7_8_PHASE10_WALL_THIN_M
            and dz > cfg.V7_8_PHASE10_WALL_MIN_DZ_M
            and z_min > float(floor_z) + cfg.V7_8_PHASE10_WALL_MIN_ELEVATION_M):
        return "wall"
    return None


def _select_spatial_neighbors(
    seed: Dict,
    all_nodes: List[Dict],
    background_labels: Set[str],
    max_n: int,
    floor_z: Optional[float] = None,
    ceiling_z: Optional[float] = None,
) -> List[Tuple[float, int]]:
    """
    seed의 type 무관 spatial 이웃 (배경 제외). gap 오름차순, 최대 max_n.

    `cfg.V7_8_PHASE10_SURFACE_FILTER_ENABLED = True` 면 surface-mounted
    cross-cut 추가: seed 와 candidate 모두 None 아닌 surface_class 가지고
    서로 다르면 drop (예: 벽-블라인드 vs 천장-조명). free-standing
    (surface_class=None) 객체는 영향 없음.

    Returns: [(gap, neighbor_idx), ...]
    """
    radius = _adaptive_radius(seed)
    seed_idx = seed["index"]
    surface_filter_on = bool(getattr(
        cfg, "V7_8_PHASE10_SURFACE_FILTER_ENABLED", False
    ))
    seed_surface = (
        _surface_class(seed, floor_z, ceiling_z) if surface_filter_on else None
    )
    cands: List[Tuple[float, int]] = []
    for n in all_nodes:
        if n["index"] == seed_idx:
            continue
        lbl = (n.get("clip_label") or "").strip().lower()
        if lbl in background_labels:
            continue
        gap = _bbox_gap(seed, n)
        if gap > radius:
            continue
        if surface_filter_on and seed_surface is not None:
            cand_surface = _surface_class(n, floor_z, ceiling_z)
            if cand_surface is not None and cand_surface != seed_surface:
                continue   # cross-surface cut
        cands.append((gap, int(n["index"])))
    cands.sort(key=lambda x: x[0])
    return cands[:max_n]


def _mask_frames_from_topk(
    node: Dict,
    obj_to_masks_by_str: Dict[str, List],
) -> List[int]:
    """Return clip_topk_frames that actually have a mask for this object."""
    node_id = str(node.get("id", ""))
    visible = _frames_with_mask(node_id, obj_to_masks_by_str)
    out: List[int] = []
    for f in list(node.get("clip_topk_frames") or []):
        fi = int(f)
        if fi in visible and fi not in out:
            out.append(fi)
    return out


def _eff_topk(
    node: Dict,
    obj_to_masks_by_str: Dict[str, List],
) -> List[int]:
    """Effective top-K = clip_topk_frames intersected with frames having a mask
    for this object. Rank order preserved."""
    return _mask_frames_from_topk(node, obj_to_masks_by_str)


def _apply_step0_filter(
    nodes: List[Dict],
    rough_children: Dict[int, List[int]],
    rough_related: Dict[int, Optional[int]],
    obj_to_masks_by_str: Dict[str, List],
) -> Tuple[List[Dict], Dict[int, List[int]], Dict[int, Optional[int]], Dict[str, List[int]]]:
    """Step 0 — keyframe-level validity cut.

    NOTE: filter_action == "remove" nodes were already dropped upstream by
    ``_apply_remove`` (Phase 10 Step B). This function only checks (a) whether
    the node has any mask at all, and (b) whether its top-K contains at least
    one frame where the mask is present.

    Returns
    -------
    valid_nodes      : nodes that survived the cut
    rough_children'  : entries with cut anchor removed; cut children removed from lists
    rough_related'   : cut dynamics removed; if anchor was cut, downgraded to None
    excluded         : {"no_mask": [...], "no_eff_topk": [...]} cut-reason index sets
    """
    excluded: Dict[str, List[int]] = {"no_mask": [], "no_eff_topk": []}
    valid_idxs: Set[int] = set()
    valid_nodes: List[Dict] = []
    for n in nodes:
        idx = int(n["index"])
        nid = str(n.get("id", ""))
        if not _frames_with_mask(nid, obj_to_masks_by_str):
            excluded["no_mask"].append(idx)
            continue
        if not _eff_topk(n, obj_to_masks_by_str):
            excluded["no_eff_topk"].append(idx)
            continue
        valid_idxs.add(idx)
        valid_nodes.append(n)

    new_rough_children: Dict[int, List[int]] = {}
    for s_idx, ch in rough_children.items():
        if int(s_idx) not in valid_idxs:
            continue
        new_rough_children[int(s_idx)] = [int(c) for c in ch if int(c) in valid_idxs]

    new_rough_related: Dict[int, Optional[int]] = {}
    for d_idx, s_idx in rough_related.items():
        if int(d_idx) not in valid_idxs:
            continue
        if s_idx is None or int(s_idx) not in valid_idxs:
            new_rough_related[int(d_idx)] = None
        else:
            new_rough_related[int(d_idx)] = int(s_idx)

    for k in excluded:
        excluded[k] = sorted(excluded[k])
    return valid_nodes, new_rough_children, new_rough_related, excluded


def _export_keyframe_rgbd_for_next(
    out_dir: str,
    sample_indices: Iterable[int],
    image_paths: List[str],
    depth_paths: Optional[List[str]] = None,
    poses_c2w: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Copy the unique keyframe RGB / depth files and dump matching poses.

    Inputs are parallel lists/arrays indexed by sample index (i.e. already
    strided). Output filenames keep the source basename so the original frame
    index stays recoverable. ``traj.txt`` rows are written in ascending sample
    index order, one 16-float row per line.

    Returns a small report dict (counts and any missing files) for logging.
    """
    os.makedirs(out_dir, exist_ok=True)
    sample_indices = sorted({int(i) for i in sample_indices})
    n_samples = len(image_paths)

    saved_rgb = 0
    saved_depth = 0
    pose_lines: List[str] = []
    missing_rgb: List[int] = []
    missing_depth: List[int] = []
    out_of_range: List[int] = []
    rows: List[Dict[str, Any]] = []

    for idx in sample_indices:
        if idx < 0 or idx >= n_samples:
            out_of_range.append(idx)
            continue

        rgb_src = image_paths[idx]
        rgb_dst = os.path.join(out_dir, os.path.basename(rgb_src))
        if os.path.isfile(rgb_src):
            shutil.copy2(rgb_src, rgb_dst)
            saved_rgb += 1
        else:
            missing_rgb.append(idx)

        if depth_paths is not None and idx < len(depth_paths):
            dep_src = depth_paths[idx]
            dep_dst = os.path.join(out_dir, os.path.basename(dep_src))
            if os.path.isfile(dep_src):
                shutil.copy2(dep_src, dep_dst)
                saved_depth += 1
            else:
                missing_depth.append(idx)

        if poses_c2w is not None and idx < len(poses_c2w):
            mat = np.asarray(poses_c2w[idx], dtype=np.float64).reshape(-1)
            if mat.size != 16:
                raise ValueError(
                    f"poses_c2w[{idx}] has {mat.size} floats, expected 16"
                )
            pose_lines.append(" ".join(f"{v:.18e}" for v in mat))

        rows.append({
            "sample_idx": idx,
            "rgb": os.path.basename(rgb_src) if rgb_src else None,
            "depth": (
                os.path.basename(depth_paths[idx])
                if depth_paths is not None and idx < len(depth_paths) else None
            ),
        })

    if pose_lines:
        with open(os.path.join(out_dir, "traj.txt"), "w") as f:
            f.write("\n".join(pose_lines) + "\n")

    manifest = {
        "num_frames": len(sample_indices),
        "saved_rgb": saved_rgb,
        "saved_depth": saved_depth,
        "saved_poses": len(pose_lines),
        "missing_rgb_sample_idx": missing_rgb,
        "missing_depth_sample_idx": missing_depth,
        "out_of_range_sample_idx": out_of_range,
        "frames": rows,
    }
    with open(os.path.join(out_dir, "frames_meta.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _has_mask_in_frame(
    node: Dict,
    frame: int,
    obj_to_masks_by_str: Dict[str, List],
) -> bool:
    return int(frame) in _frames_with_mask(
        str(node.get("id", "")), obj_to_masks_by_str,
    )


def _select_global_orphan_keyframes(
    orphans: List[Dict],
    obj_to_masks_by_str: Dict[str, List],
    max_keyframes: int,
) -> Tuple[List[Tuple[int, List[int]]], Set[int], List[int], List[Dict]]:
    """
    Pick shared orphan keyframes by global mention count, then stop once every
    coverable orphan has appeared at least once.

    max_keyframes <= 0 means no fixed cap: keep selecting from each orphan's
    top-K mask frames until all coverable orphans are covered.
    """
    frames_by_obj: Dict[int, List[int]] = {}
    mentioned_by_frame: Dict[int, Set[int]] = {}
    no_keyframe: List[int] = []

    for orphan in orphans:
        idx = int(orphan["index"])
        frames = _mask_frames_from_topk(orphan, obj_to_masks_by_str)
        if not frames:
            no_keyframe.append(idx)
            continue
        frames_by_obj[idx] = frames
        for rank, f in enumerate(frames):
            mentioned_by_frame.setdefault(int(f), set()).add(idx)

    uncovered: Set[int] = set(frames_by_obj.keys())
    selected: List[Tuple[int, List[int]]] = []
    log: List[Dict] = []

    unlimited = max_keyframes is None or int(max_keyframes) <= 0
    while (
        uncovered
        and mentioned_by_frame
        and (unlimited or len(selected) < int(max_keyframes))
    ):
        best: Optional[Tuple[int, int, int, int, Set[int]]] = None
        for frame, obj_idxs in mentioned_by_frame.items():
            covered = obj_idxs & uncovered
            if not covered:
                continue
            # covered count first, then total mentions, then smaller frame id.
            key = (len(covered), len(obj_idxs), -int(frame), int(frame))
            if best is None or key > best[:4]:
                best = (*key, set(covered))
        if best is None:
            break
        _, mention_count, _, frame, covered = best
        covered_sorted = sorted(int(x) for x in covered)
        selected.append((int(frame), covered_sorted))
        uncovered -= covered
        log.append({
            "frame": int(frame),
            "covered_orphans": covered_sorted,
            "mention_count": int(mention_count),
            "remaining_after": sorted(int(x) for x in uncovered),
        })

    if uncovered:
        log.append({
            "reason": (
                "max_keyframes_exhausted"
                if not unlimited else
                "no_covering_frame_left"
            ),
            "max_keyframes": (
                int(max_keyframes) if max_keyframes is not None else None
            ),
            "remaining": sorted(int(x) for x in uncovered),
        })

    return selected, uncovered, no_keyframe, log


def _build_orphan_3d_prompt(
    group: StaticGroup,
    nodes_by_idx: Dict[int, Dict],
    floor_z: float,
    ceiling_z: float,
    open_vocab: bool = False,
) -> str:
    """Text-only orphan relation prompt for objects without keyframe masks.

    open_vocab=True 면 자유 phrase + confidence 출력 schema.
    """
    red_idx = int(group.static_idx)
    red_node = nodes_by_idx[red_idx]
    lines = [f"  RED    — {_obj_summary_line(red_node)}"]
    for nb_idx in group.visible_dynamics:
        nb_node = nodes_by_idx.get(int(nb_idx))
        if nb_node is None:
            continue
        dist = _bbox_gap(red_node, nb_node)
        lines.append(
            f"  CANDIDATE idx={int(nb_idx)} — {_obj_summary_line(nb_node)}, "
            f"bbox_gap_to_RED={dist:.2f} m"
        )

    room_line = (
        f"Room context: floor_z = {floor_z:.2f} m, ceiling_z = {ceiling_z:.2f} m "
        f"(room_height = {ceiling_z - floor_z:.2f} m)"
    )

    if open_vocab:
        return f"""You are inferring spatial object relations from 3D metadata only.
There is NO image for the RED object (no valid keyframe mask).

The RED object is the primary focus. Candidate objects are already restricted
to an adaptive radius based on RED object size. Evaluate ONLY (RED ↔ candidate)
pairs — do NOT generate candidate-candidate edges.

Be conservative. Being nearby is not enough — emit an edge only when the 3D
bbox metadata strongly supports a relation. Empty [] is valid and preferred
when uncertain.

Relation vocabulary: OPEN. Use ANY natural-language phrase (1-3 words,
lowercase) that best describes the spatial / physical / functional relation
inferred from bbox dimensions, z ranges, and bbox_gap. Examples of valid
forms: "on", "rests on", "leans against", "tucked under", "next to",
"behind", "above", "below". Do NOT use vague filler like "related to".

Direction convention:
  source = child / lower / contained / mounted / dependent
  target = parent / upper / container / base / supporting

Objects:
{chr(10).join(lines)}

{room_line}

Output a JSON array only. Every edge MUST involve RED (idx={red_idx}) as
source OR target. At most ONE edge per directed pair.

JSON schema per edge:
  {{"source_idx": <idx>, "target_idx": <idx, != source_idx>,
    "relation":   "<free phrase, 1-3 words, lowercase>",
    "confidence": <float in [0.0, 1.0]>,
    "reason":     "cite bbox dimensions, z ranges, and bbox_gap_to_RED"}}

Drop any edge with confidence below 0.5 (do not emit).
"""
    return f"""You are inferring spatial object relations from 3D metadata only.
There is NO image for this object because no valid keyframe mask exists.

The RED object is the primary focus. Candidate objects are already restricted
to an adaptive radius based on RED object size. Evaluate ONLY relations between
RED and each candidate. Do NOT generate candidate-candidate edges.

Be conservative. Being nearby is not enough. Emit an edge only when the 3D bbox
metadata strongly supports a relation. Empty [] is valid and preferred when
uncertain.

Allowed relations:
on, in, attached_to, against, above, under, near, with

Objects:
{chr(10).join(lines)}

{room_line}

Output a JSON array only. Every edge must involve RED idx={red_idx}.
Schema:
  {{"source_idx": <idx>, "relation": "<relation>", "target_idx": <idx>,
    "reason": "cite bbox dimensions, z ranges, and bbox_gap_to_RED"}}
"""


def _write_debug_objects(
    path: str,
    groups: List[StaticGroup],
    nodes_by_idx: Dict[int, Dict],
    reasons_by_seed: Optional[Dict[int, str]] = None,
) -> None:
    """Save 3D-only orphan candidates for later inspection."""
    if not groups:
        return
    if reasons_by_seed is None:
        reasons_by_seed = {}
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for grp in groups:
                seed = nodes_by_idx.get(int(grp.static_idx))
                if seed is None:
                    continue
                reason = reasons_by_seed.get(
                    int(grp.static_idx),
                    "no_selected_keyframe_mask",
                )
                f.write("=" * 80 + "\n")
                f.write(f"seed_idx={grp.static_idx} reason={reason}\n")
                f.write(f"seed: {_obj_summary_line(seed)}\n")
                f.write(f"adaptive_radius={_adaptive_radius(seed):.3f} m\n")
                f.write("neighbors:\n")
                for nb_idx in grp.visible_dynamics:
                    nb = nodes_by_idx.get(int(nb_idx))
                    if nb is None:
                        continue
                    f.write(
                        f"  - gap={_bbox_gap(seed, nb):.3f} m; "
                        f"{_obj_summary_line(nb)}\n"
                    )
    except Exception as e:
        logger.warning(f"[v7_8] debug_object.txt save failed: {e}")


# ════════════════════════════════════════════════════════════════════════════
# Helper — Stage 1 keyframe selection (anchor.eff_topk set-cover only)
# ════════════════════════════════════════════════════════════════════════════

def _select_keyframes_for_anchor(
    seed_node: Dict,
    member_indices: List[int],
    by_idx: Dict[int, Dict],
    obj_to_masks_by_str: Dict[str, List],
    max_K: int,
    fill_to_max: bool = False,
) -> Tuple[List[Tuple[int, List[int]]], List[int], List[Dict]]:
    """Stage 1: set-cover greedy on the anchor's eff_topk pool.

    Per-iter priority:
      (1) frame covering the most uncovered members
      (2) tie-break: smaller anchor-rank (= anchor is more visible there)
      (3) tie-break: smaller frame id
    Cap = max_K. Early exit when ``uncovered == ∅``.

    `fill_to_max` (False by default): when True, after set-cover terminates
    early (all members covered), continue picking additional frames from the
    anchor's eff_topk in rank order until len(keyframes) == max_K. The extra
    frames add no new member coverage but provide multi-view cross-check for
    the MLLM. The legacy export selector keeps False (minimize frames for
    RGB_D_for_next); the multiview edge selector passes True (maximize
    multi-view evidence per anchor).

    No makeup pass — members left uncovered are returned as ``carryover`` and
    handed off to Stage 2 (the anchor<->child relation stays in
    ``rough_children`` metadata, so semantic information is preserved).

    Returns
    -------
    keyframes : [(frame, [covered_members])...] — never contains duplicate frames
    carryover : member ids left uncovered (deferred to Stage 2)
    iter_log
    """
    pool = _eff_topk(seed_node, obj_to_masks_by_str)
    iter_log: List[Dict] = [{
        "pool_source": "anchor_eff_topk",
        "pool_size": len(pool),
        "pool_frames": list(pool),
        "fill_to_max": bool(fill_to_max),
    }]
    if not pool:
        # Defensive: Step 0 should have already cut this anchor.
        return [], sorted(int(m) for m in member_indices), iter_log

    m_frames: Dict[int, Set[int]] = {}
    for m in member_indices:
        mi = int(m)
        mn = by_idx.get(mi)
        m_frames[mi] = (
            _frames_with_mask(str(mn.get("id", "")), obj_to_masks_by_str)
            if mn is not None else set()
        )

    rank_of = {int(f): i for i, f in enumerate(pool)}
    keyframes: List[Tuple[int, List[int]]] = []
    uncovered: Set[int] = set(int(m) for m in member_indices)

    for iteration in range(1, int(max_K) + 1):
        if not uncovered:
            break
        best_key: Optional[Tuple[int, int, int]] = None
        best_pick: Optional[Tuple[int, List[int]]] = None
        for f in pool:
            fi = int(f)
            covered = sorted(m for m in uncovered if fi in m_frames.get(m, set()))
            if not covered:
                continue
            key = (len(covered), -rank_of[fi], -fi)  # larger key wins
            if best_key is None or key > best_key:
                best_key = key
                best_pick = (fi, covered)
        if best_pick is None:
            break
        f_pick, covered = best_pick
        keyframes.append((f_pick, list(covered)))
        iter_log.append({
            "iter": iteration, "frame": f_pick,
            "anchor_rank": rank_of[f_pick],
            "covered_here": list(covered),
        })
        uncovered -= set(covered)

    # Phase 2 — fill remaining slots up to max_K from anchor.eff_topk in rank
    # order (multi-view cross-check, no new coverage).
    if fill_to_max and len(keyframes) < int(max_K):
        chosen_frames = {int(f) for f, _ in keyframes}
        for f in pool:
            if len(keyframes) >= int(max_K):
                break
            fi = int(f)
            if fi in chosen_frames:
                continue
            # Members visible in this filler frame (for prompt color mapping)
            covered_here = sorted(
                int(m) for m in member_indices
                if fi in m_frames.get(int(m), set())
            )
            keyframes.append((fi, covered_here))
            chosen_frames.add(fi)
            iter_log.append({
                "iter": "fill",
                "frame": fi,
                "anchor_rank": rank_of[fi],
                "covered_here": list(covered_here),
                "purpose": "multi_view_cross_check",
            })

    return keyframes, sorted(int(u) for u in uncovered), iter_log


# ════════════════════════════════════════════════════════════════════════════
# Step I — static-with-children groups (Step J 입력)
# ════════════════════════════════════════════════════════════════════════════

def select_static_children_groups_v7_8(
    nodes: List[Dict],
    rough_children: Dict[int, List[int]],
    obj_to_masks_by_str: Dict[str, List],
    max_keyframes_per_group: int,
) -> Tuple[List[StaticGroup], List[int], Dict]:
    """Stage 1 — anchor + children groups.

    For each anchor, run set-cover greedy on its ``eff_topk`` pool to cover its
    children with as few frames as possible. Children left uncovered are NOT
    made up with extra frames — they flow into ``carryover`` and are handled
    by Stage 2.

    Returns
    -------
    groups            : [StaticGroup(anchor, frame, [covered_children])...]
    stage1_carryover  : child ids deferred to Stage 2 (anchor<->child relation
                        is preserved in ``rough_children`` metadata)
    log
    """
    by_idx = {n["index"]: n for n in nodes}
    groups: List[StaticGroup] = []
    carryover: List[int] = []
    log: Dict[str, Any] = {"groups": [], "carryover": []}

    for s_idx, children in rough_children.items():
        if not children:
            continue   # solo static → Stage 2 (orphan grouping)
        s_node = by_idx.get(s_idx)
        if s_node is None:
            continue

        kfs, un, kf_log = _select_keyframes_for_anchor(
            seed_node=s_node,
            member_indices=list(children),
            by_idx=by_idx,
            obj_to_masks_by_str=obj_to_masks_by_str,
            max_K=max_keyframes_per_group,
        )
        for frame, covered in kfs:
            groups.append(StaticGroup(
                static_idx=int(s_idx), frame=int(frame),
                visible_dynamics=list(covered),
            ))
        if un:
            carryover.extend(int(u) for u in un)
            for u in un:
                log["carryover"].append({
                    "static_idx": int(s_idx), "child_idx": int(u),
                    "reason": (
                        "not covered by anchor.eff_topk set-cover "
                        f"(max_K={max_keyframes_per_group}); "
                        "deferred to Stage 2"
                    ),
                })
        log["groups"].append({
            "static_idx": int(s_idx),
            "children": sorted(int(c) for c in children),
            "keyframes": [(f, c) for (f, c) in kfs],
            "iter_log": kf_log,
        })
    return groups, carryover, log


# ════════════════════════════════════════════════════════════════════════════
# Step K_v7_8 — orphan spatial groups (type-agnostic)
# ════════════════════════════════════════════════════════════════════════════

def select_orphan_groups_v7_8(
    nodes: List[Dict],
    rough_children: Dict[int, List[int]],
    rough_related: Dict[int, Optional[int]],
    stage1_carryover: List[int],
    obj_to_masks_by_str: Dict[str, List],
    background_labels: Set[str],
    max_neighbors: int,
    max_keyframes: int,
) -> Tuple[List[StaticGroup], List[StaticGroup], List[Dict], Dict]:
    """Stage 2 — keyframe + edge groups for objects not bound by Stage 1.

    Keyframes are picked once globally over the whole orphan pool via set-cover.
    Edge-inference groups are then formed per (frame, seed) with each seed's
    spatial neighbors.

    Stage 1 carryover children join the orphan pool here and go through the same
    set-cover path.
    """
    by_idx = {n["index"]: n for n in nodes}
    carryover_set = {int(x) for x in stage1_carryover}

    # Members already covered by Stage 1 (anchor + its children) — skip unless
    # they were carried over.
    stage1_covered: Set[int] = set()
    for s_idx, ch in rough_children.items():
        if ch:
            stage1_covered.add(int(s_idx))
            stage1_covered.update(int(c) for c in ch)

    # Orphans = (objects not in any Stage 1 group) ∪ (Stage 1 carryover children)
    orphans: List[Dict] = []
    for n in nodes:
        idx = int(n["index"])
        if idx in stage1_covered and idx not in carryover_set:
            continue
        orphans.append(n)

    groups: List[StaticGroup] = []
    metadata_groups: List[StaticGroup] = []
    no_relation: List[Dict] = []
    log: Dict[str, Any] = {
        "orphan_groups": [],
        "orphan_frame_skips": [],
        "no_relation": [],
        "global_keyframes": [],
        "no_keyframe_objects": [],
        "metadata_groups": [],
    }

    neighbor_cache: Dict[int, List[Tuple[float, int]]] = {}
    for orphan in orphans:
        seed_idx = int(orphan["index"])
        radius = _adaptive_radius(orphan)
        # spatial 이웃 (type 무관)
        cands = _select_spatial_neighbors(
            seed=orphan, all_nodes=nodes,
            background_labels=background_labels,
            max_n=max_neighbors,
        )
        if not cands:
            no_relation.append({
                "seed_idx": seed_idx,
                "reason": f"no spatial neighbor within {radius:.2f}m",
            })
            continue
        neighbor_cache[seed_idx] = cands

    active_orphans = [o for o in orphans if int(o["index"]) in neighbor_cache]
    selected_kfs, uncovered, no_keyframe, kf_log = _select_global_orphan_keyframes(
        active_orphans,
        obj_to_masks_by_str=obj_to_masks_by_str,
        max_keyframes=max_keyframes,
    )
    log["global_keyframes"] = kf_log
    log["no_keyframe_objects"] = sorted(int(x) for x in no_keyframe)

    # Image-backed groups: track which orphans got at least one image-based entry.
    # Per-(seed, frame) skips go to log["orphan_frame_skips"], NOT no_relation —
    # the orphan may still be covered by another selected frame, and if not,
    # falls through to 3D-only fallback below.
    image_resolved_orphans: Set[int] = set()
    for frame, orphan_idxs in selected_kfs:
        for seed_idx in orphan_idxs:
            seed_node = by_idx.get(seed_idx)
            if seed_node is None:
                continue
            visible_neighbors: List[int] = []
            for _, nb_idx in neighbor_cache.get(seed_idx, []):
                nb_node = by_idx.get(nb_idx)
                if nb_node is None:
                    continue
                if _has_mask_in_frame(nb_node, frame, obj_to_masks_by_str):
                    visible_neighbors.append(int(nb_idx))
            if not visible_neighbors:
                log["orphan_frame_skips"].append({
                    "seed_idx": int(seed_idx),
                    "frame": int(frame),
                    "reason": "no spatial neighbor visible in this keyframe",
                })
                continue
            groups.append(StaticGroup(
                static_idx=int(seed_idx),
                frame=int(frame),
                visible_dynamics=visible_neighbors,
            ))
            image_resolved_orphans.add(int(seed_idx))
            log["orphan_groups"].append({
                "seed_idx": int(seed_idx),
                "frame": int(frame),
                "radius": float(_adaptive_radius(seed_node)),
                "neighbors_in_radius": [
                    (int(idx), float(g))
                    for g, idx in neighbor_cache.get(seed_idx, [])
                ],
                "visible_neighbors": visible_neighbors,
            })

    if uncovered:
        logger.warning(
            f"[v7_8] {len(uncovered)} A-group orphans not covered after "
            f"max_keyframes={max_keyframes} — falling back to 3D-only. "
            f"Consider raising V7_8_PHASE10_SOLO_MAX_KEYFRAMES."
        )

    # 3D-only fallback. 분류:
    #   1) no_top_k_mask        : top-K 마스크 자체가 없음 (B 그룹 — 너무 작아서
    #                             keyframe 마스크 선정 단계에서 누락). 이미지 없이
    #                             3D 메타정보만으로 엣지 추론.
    #   2) exceeded_kf_budget   : set-cover에서 max_keyframes 한도로 frame 못 받음.
    #                             max_keyframes=50이면 거의 발생 안 함.
    #   3) no_visible_neighbor  : 선택된 keyframe(들) 모두에서 spatial neighbor가
    #                             하나도 안 보임 → image-based 경로 fail, fallback.
    no_keyframe_set = set(int(x) for x in no_keyframe)
    uncovered_set = set(int(x) for x in uncovered)
    active_orphan_idxs = set(neighbor_cache.keys())
    fallback_idxs = no_keyframe_set | (active_orphan_idxs - image_resolved_orphans)

    for seed_idx in sorted(fallback_idxs):
        if seed_idx not in neighbor_cache:
            continue
        neighbors = [int(idx) for _, idx in neighbor_cache.get(seed_idx, [])]
        if not neighbors:
            continue
        if seed_idx in no_keyframe_set:
            reason_tag = "no_top_k_mask"
            reason_detail = (
                "no top-K mask available (likely too small to be detected); "
                "using 3D metadata only"
            )
        elif seed_idx in uncovered_set:
            reason_tag = "exceeded_kf_budget"
            reason_detail = (
                f"set-cover hit max_keyframes={max_keyframes} before picking "
                f"a frame for this orphan; using 3D metadata only"
            )
        else:
            reason_tag = "no_visible_neighbor"
            reason_detail = (
                "covered by selected keyframe(s) but no spatial neighbor "
                "visible in any of them; using 3D metadata only"
            )
        metadata_groups.append(StaticGroup(
            static_idx=int(seed_idx),
            frame=-1,
            visible_dynamics=neighbors,
        ))
        log["metadata_groups"].append({
            "seed_idx": int(seed_idx),
            "reason": reason_tag,
            "reason_detail": reason_detail,
            "radius": float(_adaptive_radius(by_idx[seed_idx])),
            "neighbors": [
                (int(idx), float(g))
                for g, idx in neighbor_cache.get(seed_idx, [])
            ],
        })
    log["no_relation"] = no_relation
    return groups, metadata_groups, no_relation, log


# ════════════════════════════════════════════════════════════════════════════
# Edge-only keyframe selection (parallel to the export-only path above)
# ════════════════════════════════════════════════════════════════════════════
# The selectors below are used only to drive the GPT calls. The legacy
# `select_static_children_groups_v7_8` and `select_orphan_groups_v7_8` are kept
# intact and used solely to compute the unique frame set saved to
# `RGB_D_for_next/` so that downstream scene-graph-update modules see no change.


@dataclass
class AnchorMultiviewGroup:
    """Stage 1 group bundled across the K keyframes selected for one anchor.

    `all_children` holds children that are visible in at least one of the K
    keyframes (image-backed). `carryover_children` holds children that the
    anchor's eff_topk pool failed to cover — they are still part of the
    rough_children relation, just not visible in any of these frames, and are
    attached to the same Stage 1 prompt as 3D-only entries (bbox metadata
    without an image).
    """
    anchor_idx: int
    frames: List[int]                                 # set-cover order
    children_per_frame: Dict[int, List[int]] = field(default_factory=dict)
    all_children: List[int] = field(default_factory=list)
    carryover_children: List[int] = field(default_factory=list)


def select_static_children_groups_multiview_v7_8(
    nodes: List[Dict],
    rough_children: Dict[int, List[int]],
    obj_to_masks_by_str: Dict[str, List],
    max_keyframes_per_group: int,
) -> Tuple[List[AnchorMultiviewGroup], List[int], Dict]:
    """Stage 1 (edge path) — same anchor.eff_topk set-cover, but bundle the
    selected K frames into a single group per anchor (multi-view ready).

    Returns
    -------
    groups            : one ``AnchorMultiviewGroup`` per anchor with children
    stage1_carryover  : children left uncovered (handed off to Stage 2)
    log
    """
    by_idx = {n["index"]: n for n in nodes}
    groups: List[AnchorMultiviewGroup] = []
    carryover: List[int] = []
    log: Dict[str, Any] = {"groups": [], "carryover": []}

    for s_idx, children in rough_children.items():
        if not children:
            continue
        s_node = by_idx.get(s_idx)
        if s_node is None:
            continue
        kfs, un, kf_log = _select_keyframes_for_anchor(
            seed_node=s_node,
            member_indices=list(children),
            by_idx=by_idx,
            obj_to_masks_by_str=obj_to_masks_by_str,
            max_K=max_keyframes_per_group,
            fill_to_max=True,        # multi-view edge path: always fill to K
        )
        if not kfs:
            # anchor itself unreachable — defer all children to Stage 2
            carryover.extend(int(c) for c in children)
            log["carryover"].extend(
                {"static_idx": int(s_idx), "child_idx": int(c),
                 "reason": "anchor.eff_topk empty"}
                for c in children
            )
            continue

        frames = [int(f) for f, _ in kfs]
        cpf = {int(f): list(int(x) for x in cov) for f, cov in kfs}
        all_cov: Set[int] = set()
        for cov in cpf.values():
            all_cov.update(cov)

        anchor_carryover = sorted(int(u) for u in un)
        groups.append(AnchorMultiviewGroup(
            anchor_idx=int(s_idx),
            frames=frames,
            children_per_frame=cpf,
            all_children=sorted(all_cov),
            carryover_children=anchor_carryover,
        ))
        if un:
            log["carryover"].extend(
                {"static_idx": int(s_idx), "child_idx": int(u),
                 "reason": "not covered by anchor.eff_topk set-cover; "
                           "kept in Stage 1 as 3D-only entry"}
                for u in un
            )
        log["groups"].append({
            "static_idx": int(s_idx),
            "children": sorted(int(c) for c in children),
            "frames": frames,
            "children_per_frame": cpf,
            "iter_log": kf_log,
        })
    return groups, carryover, log


def select_orphan_groups_top1_v7_8(
    nodes: List[Dict],
    rough_children: Dict[int, List[int]],
    rough_related: Dict[int, Optional[int]],
    stage1_carryover: List[int],
    obj_to_masks_by_str: Dict[str, List],
    background_labels: Set[str],
    max_neighbors: int,
    floor_z: Optional[float] = None,
    ceiling_z: Optional[float] = None,
) -> Tuple[List[StaticGroup], List[StaticGroup], List[Dict], Dict]:
    """Stage 2 (edge path) — each orphan picks its OWN best frame
    (``eff_topk[0]``) and pairs with whichever spatial neighbors are visible
    in that frame.

    No global set-cover here. Orphans whose top-1 frame has no visible
    spatial neighbor fall back to the existing 3D-only metadata path.
    """
    by_idx = {n["index"]: n for n in nodes}
    carryover_set = {int(x) for x in stage1_carryover}

    stage1_covered: Set[int] = set()
    for s_idx, ch in rough_children.items():
        if ch:
            stage1_covered.add(int(s_idx))
            stage1_covered.update(int(c) for c in ch)

    orphans: List[Dict] = []
    for n in nodes:
        idx = int(n["index"])
        if idx in stage1_covered and idx not in carryover_set:
            continue
        orphans.append(n)

    groups: List[StaticGroup] = []
    metadata_groups: List[StaticGroup] = []
    no_relation: List[Dict] = []
    log: Dict[str, Any] = {
        "orphan_groups": [],
        "no_relation": [],
        "metadata_groups": [],
    }

    for orphan in orphans:
        seed_idx = int(orphan["index"])
        radius = _adaptive_radius(orphan)
        cands = _select_spatial_neighbors(
            seed=orphan, all_nodes=nodes,
            background_labels=background_labels,
            max_n=max_neighbors,
            floor_z=floor_z,
            ceiling_z=ceiling_z,
        )
        if not cands:
            no_relation.append({
                "seed_idx": seed_idx,
                "reason": f"no spatial neighbor within {radius:.2f}m",
            })
            continue

        eff = _eff_topk(orphan, obj_to_masks_by_str)
        if not eff:
            # Step 0 should have cut this — defensive fallback to 3D-only.
            metadata_groups.append(StaticGroup(
                static_idx=seed_idx, frame=-1,
                visible_dynamics=[int(n) for _, n in cands],
            ))
            log["metadata_groups"].append({
                "seed_idx": seed_idx, "reason": "no_eff_topk_defensive",
            })
            continue

        best_frame = int(eff[0])
        visible_neighbors = [
            int(nb_idx)
            for _, nb_idx in cands
            if _has_mask_in_frame(by_idx[nb_idx], best_frame, obj_to_masks_by_str)
        ]
        if visible_neighbors:
            groups.append(StaticGroup(
                static_idx=seed_idx,
                frame=best_frame,
                visible_dynamics=visible_neighbors,
            ))
            log["orphan_groups"].append({
                "seed_idx": seed_idx,
                "frame": best_frame,
                "radius": float(radius),
                "neighbors_in_radius": [
                    (int(idx), float(g)) for g, idx in cands
                ],
                "visible_neighbors": visible_neighbors,
            })
        else:
            metadata_groups.append(StaticGroup(
                static_idx=seed_idx, frame=-1,
                visible_dynamics=[int(n) for _, n in cands],
            ))
            log["metadata_groups"].append({
                "seed_idx": seed_idx,
                "reason": "no_visible_neighbor_in_top1_frame",
                "top1_frame": best_frame,
                "neighbors": [(int(n), float(g)) for g, n in cands],
            })

    log["no_relation"] = no_relation
    return groups, metadata_groups, no_relation, log


# ════════════════════════════════════════════════════════════════════════════
# Main entry — infer_semantic_edges_v7_8
# ════════════════════════════════════════════════════════════════════════════

def infer_semantic_edges_v7_8(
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
    nearby_n_for_solo: int = 6,         # (legacy 인자, v7_8에서 미사용)
    unmatched_closest_n: int = 8,        # (legacy 인자, v7_8에서 미사용)
    background_labels: Optional[Set[str]] = None,
    save_responses: bool = True,
    depth_paths: Optional[List[str]] = None,
    poses_c2w: Optional[np.ndarray] = None,
    rgbd_export_subdir: str = "RGB_D_for_next",
) -> Dict[str, Any]:
    """v7_8 Step I-K. 호출 인터페이스는 기존 infer_semantic_edges와 호환."""
    from openai import OpenAI

    if background_labels is None:
        background_labels = {"floor", "wall", "ceiling", "shower floor"}

    obj_to_masks_by_str = _normalize_obj_to_masks(obj_to_masks)

    # ── Step 0: keyframe-level validity filter ──────────────────────────
    # filter_action == "remove" was already dropped from `nodes` upstream by
    # `_apply_remove` (Phase 10 Step B). Here we only cut nodes lacking a mask
    # or lacking any visible top-K frame.
    valid_nodes, rough_children, rough_related, step0_excluded = _apply_step0_filter(
        nodes, rough_children, rough_related, obj_to_masks_by_str,
    )
    n_dropped = len(step0_excluded["no_mask"]) + len(step0_excluded["no_eff_topk"])
    if n_dropped:
        logger.info(
            f"[v7_8] Step 0 filter: dropped {n_dropped} nodes "
            f"(no_mask={len(step0_excluded['no_mask'])}, "
            f"no_eff_topk={len(step0_excluded['no_eff_topk'])}); "
            f"surviving {len(valid_nodes)}/{len(nodes)}"
        )
    by_idx = {n["index"]: n for n in valid_nodes}

    keyframe_dir = (
        os.path.join(save_dir, "keyframe_selection") if save_dir else None
    )
    response_dir = (
        os.path.join(save_dir, "semantic_edges") if save_dir else None
    )
    if keyframe_dir:
        os.makedirs(keyframe_dir, exist_ok=True)
    if save_responses and response_dir:
        os.makedirs(response_dir, exist_ok=True)

    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    # ── EXPORT path: compute frame set for RGB_D_for_next using the legacy
    # selectors (untouched). This guarantees the downstream scene-graph-update
    # module sees the same frame set as before regardless of edge-path changes.
    j_groups_exp, _carry_exp, _ = select_static_children_groups_v7_8(
        nodes=valid_nodes, rough_children=rough_children,
        obj_to_masks_by_str=obj_to_masks_by_str,
        max_keyframes_per_group=max_keyframes_per_group,
    )
    k_groups_exp, _meta_exp, _, _ = select_orphan_groups_v7_8(
        nodes=valid_nodes, rough_children=rough_children,
        rough_related=rough_related, stage1_carryover=_carry_exp,
        obj_to_masks_by_str=obj_to_masks_by_str,
        background_labels=background_labels,
        max_neighbors=cfg.V7_8_PHASE10_SOLO_MAX_NEIGHBORS,
        max_keyframes=cfg.V7_8_PHASE10_SOLO_MAX_KEYFRAMES,
    )
    export_frames = sorted({
        int(g.frame) for g in (j_groups_exp + k_groups_exp) if g.frame >= 0
    })

    # ── EDGE path: anchor multi-view bundle (Stage 1) + per-orphan top-1 (Stage 2)
    j_mv_groups, stage1_carryover, j_log = select_static_children_groups_multiview_v7_8(
        nodes=valid_nodes, rough_children=rough_children,
        obj_to_masks_by_str=obj_to_masks_by_str,
        max_keyframes_per_group=max_keyframes_per_group,
    )

    # Double-pass: per-anchor partial carryover (kept as 3D-only entry in
    # Stage 1) ALSO joins the Stage 2 orphan input. The same object then gets
    # two attempts at edge inference: (a) Stage 1 paired with anchor + visible
    # siblings (3D-only), (b) Stage 2 paired with spatial neighbors using its
    # own top-1 frame. Dedup pipeline merges duplicates naturally.
    stage2_carryover_input: List[int] = list(stage1_carryover)
    for g in j_mv_groups:
        stage2_carryover_input.extend(int(c) for c in g.carryover_children)
    stage2_carryover_input = sorted(set(int(x) for x in stage2_carryover_input))

    k_groups, k_metadata_groups, k_no_relation, k_log = select_orphan_groups_top1_v7_8(
        nodes=valid_nodes,
        rough_children=rough_children,
        rough_related=rough_related,
        stage1_carryover=stage2_carryover_input,
        obj_to_masks_by_str=obj_to_masks_by_str,
        background_labels=background_labels,
        max_neighbors=cfg.V7_8_PHASE10_SOLO_MAX_NEIGHBORS,
        floor_z=floor_z,
        ceiling_z=ceiling_z,
    )

    logger.info(
        f"[v7_8] edge groups: Stage1(anchor_multiview)={len(j_mv_groups)} "
        f"(unique_frames_in_stage1={len({f for g in j_mv_groups for f in g.frames})}), "
        f"Stage2(orphan_top1)={len(k_groups)}, "
        f"Stage2_3d_only={len(k_metadata_groups)}, "
        f"no_relation={len(k_no_relation)}; "
        f"export_frames(unchanged)={len(export_frames)}"
    )

    # ── Render keyframe images (EDGE overlay cfg) ────────────────────────
    overlay_kwargs = dict(
        fill_alpha=cfg.V7_8_PHASE10_EDGE_FILL_ALPHA,
        contour_thickness=cfg.V7_8_PHASE10_EDGE_CONTOUR_THICK,
        small_area_px=None,                            # uniform fill in edge mode
        small_alpha=cfg.V7_8_PHASE10_EDGE_FILL_ALPHA,  # unused when small_area_px=None
        adaptive_thickness=bool(cfg.V7_8_PHASE10_EDGE_ADAPTIVE_THICK),
        max_adaptive_thickness=int(cfg.V7_8_PHASE10_EDGE_MAX_THICK),
        tiny_area_px=int(cfg.V7_8_PHASE10_EDGE_TINY_AREA_PX),
    )
    dual_image = bool(cfg.V7_8_PHASE10_EDGE_DUAL_IMAGE)
    open_vocab = bool(cfg.V7_8_PHASE10_EDGE_OPEN_VOCAB)
    edge_conf_thresh = float(cfg.V7_8_PHASE10_EDGE_CONF_THRESH)
    use_gpt_canonicalize = bool(cfg.V7_8_PHASE10_DEDUP_SEMANTIC_GPT)
    one_per_pair = bool(cfg.V7_8_PHASE10_DEDUP_ONE_PER_PAIR)

    # cfg flag로 prompt builder 분기
    _build_group_prompt = (
        build_group_prompt_open_vocab if open_vocab else build_group_prompt
    )
    _build_red_centric_prompt = (
        build_red_centric_prompt_open_vocab if open_vocab else build_red_centric_prompt
    )

    # Stage 1 multi-view: render each frame separately so we have K image paths
    # to attach to one GPT call per anchor. Color mapping is unioned across the
    # K frames so the SAME object keeps the SAME color across views.
    j_mv_renders: Dict[int, Dict[str, Any]] = {}
    for grp in j_mv_groups:
        if not grp.frames or not grp.all_children:
            continue
        per_frame: List[Tuple[int, str, Dict]] = []
        union_cmap: Dict[int, Tuple[str, Tuple[int, int, int]]] = {}
        for f in grp.frames:
            covered = grp.children_per_frame.get(int(f), [])
            sg = StaticGroup(
                static_idx=int(grp.anchor_idx),
                frame=int(f),
                visible_dynamics=list(covered),
            )
            tag = "_".join(str(d) for d in covered) or "none"
            fname = f"group_s{grp.anchor_idx}_f{f}_d{tag}.jpg"
            if not keyframe_dir:
                continue
            img_save = os.path.join(keyframe_dir, fname)
            cmap = render_group_image(
                sg, by_idx, image_paths, obj_to_masks_by_str, img_save,
                equal_coloring=True,
                **overlay_kwargs,
            )
            if cmap is None:
                continue
            per_frame.append((int(f), img_save, cmap))
            for idx, color in cmap.items():
                if int(idx) not in union_cmap:
                    union_cmap[int(idx)] = color
        if per_frame:
            j_mv_renders[int(grp.anchor_idx)] = {
                "per_frame": per_frame,
                "union_cmap": union_cmap,
            }

    k_images: Dict[Tuple[int, int], Tuple[str, Dict]] = {}
    for grp in k_groups:
        if not grp.visible_dynamics:
            continue
        tag = "_".join(str(d) for d in grp.visible_dynamics)
        fname = f"orphan_s{grp.static_idx}_f{grp.frame}_n{tag}.jpg"
        if keyframe_dir:
            img_save = os.path.join(keyframe_dir, fname)
            color_mapping = render_group_image(
                grp, by_idx, image_paths, obj_to_masks_by_str, img_save,
                equal_coloring=False,
                **overlay_kwargs,
            )
            if color_mapping is not None:
                k_images[(grp.static_idx, grp.frame)] = (img_save, color_mapping)

    # ── Combined relabel + edge: one GPT call per group does both. ──────
    # Streaming confidence merge — when a later group sees the same object,
    # its prompt already shows the latest (highest-confidence) label.
    relabel_acc: Dict[int, List[Dict[str, Any]]] = {}
    relabel_log: Dict[str, Any] = {"per_call_summary": []}

    def _apply_relabel_streaming(rows: List[Dict[str, Any]], source_meta: Dict[str, Any]) -> None:
        """In-place merge: keep highest-confidence label per object idx."""
        for r in rows:
            idx = int(r["idx"])
            node = by_idx.get(idx)
            if node is None:
                continue
            new_conf = float(r.get("confidence", 0.0) or 0.0)
            new_label = r["best_label"]
            entry = {**r, **source_meta}
            relabel_acc.setdefault(idx, []).append(entry)
            cur_source = node.get("clip_label_source")
            cur_conf = float(node.get("clip_label_confidence", 0.0) or 0.0)
            if cur_source != "relabel_v7_8" or new_conf > cur_conf:
                node["clip_label"] = new_label
                node["clip_label_confidence"] = new_conf
                node["clip_label_source"] = "relabel_v7_8"
                node["clip_label_history"] = relabel_acc[idx]

    # ── Stage 1 edge+relabel inference — anchor-multiview bundle ────────
    # One GPT call per anchor with all K rendered keyframes attached.
    # The same call also returns open-vocab labels for every colored object
    # (with_relabel=True), which we streaming-merge into the nodes so any
    # later group's prompt sees the updated label.
    edges: List[Dict] = []
    none_filtered: List[Dict] = []

    for grp in j_mv_groups:
        bundle = j_mv_renders.get(int(grp.anchor_idx))
        if not bundle:
            continue
        per_frame = bundle["per_frame"]                # [(frame, img_path, cmap), ...]
        union_cmap = bundle["union_cmap"]
        if not per_frame or not union_cmap:
            continue

        # Build a proxy StaticGroup whose visible_dynamics covers BOTH the
        # image-backed children AND the 3D-only carryover (so the response
        # parser accepts edges to either set). The prompt builder is told
        # which ones are 3D-only so it can render them without a color name.
        carryover_3d = [int(c) for c in grp.carryover_children
                        if int(c) not in union_cmap]
        all_in_group = list(grp.all_children) + carryover_3d
        proxy = StaticGroup(
            static_idx=int(grp.anchor_idx),
            frame=int(per_frame[0][0]),                # representative; not rendered
            visible_dynamics=all_in_group,
        )
        prompt = _build_group_prompt(
            proxy, union_cmap, by_idx, floor_z, ceiling_z,
            dual_image=dual_image,
            with_relabel=True,
            extra_3d_only_objects=carryover_3d if carryover_3d else None,
        )

        resp_path = None
        if save_responses and response_dir:
            resp_path = os.path.join(
                response_dir,
                f"response_group_anchor_{grp.anchor_idx}.txt",
            )

        # Multi-view image arg. With dual_image=True we send K (raw, overlay)
        # PAIRS: [raw_f1, overlay_f1, raw_f2, overlay_f2, ...]. Otherwise just
        # the K overlays.
        gpt_image_arg: Union[str, List[str]]
        if dual_image:
            gpt_image_arg = []
            for f, img_save, _ in per_frame:
                if 0 <= f < len(image_paths) and image_paths[f] and os.path.isfile(image_paths[f]):
                    gpt_image_arg.append(image_paths[f])
                gpt_image_arg.append(img_save)
        else:
            gpt_image_arg = [p for _, p, _ in per_frame]
        reply = _gpt_query(
            client, prompt, gpt_image_arg, model,
            response_save_path=resp_path,
            usage_label="edge_stage1",
        )
        parsed_entries, label_rows = parse_combined_response(
            reply or "", proxy, set(union_cmap.keys()),
            open_vocab=open_vocab, conf_thresh=edge_conf_thresh,
        )
        # Streaming relabel: applied BEFORE later groups see the prompt.
        _apply_relabel_streaming(label_rows, source_meta={
            "stage": "stage1_anchor_multiview",
            "anchor_idx": int(grp.anchor_idx),
            "frames": [int(f) for f, _, _ in per_frame],
        })
        relabel_log["per_call_summary"].append({
            "stage": "stage1",
            "anchor_idx": int(grp.anchor_idx),
            "frames": [int(f) for f, _, _ in per_frame],
            "labels_returned": len(label_rows),
            "objects_expected": len(union_cmap),
            "edges_returned": len(parsed_entries),
        })
        logger.info(
            f"[v7_8] Stage1 (relabel+edge): anchor={grp.anchor_idx} "
            f"frames={[int(f) for f, _, _ in per_frame]} "
            f"children(image-backed={len(grp.all_children)}, "
            f"3D-only={len(carryover_3d)}) "
            f"→ labels={len(label_rows)}, edges={len(parsed_entries)}"
        )
        for entry in parsed_entries:
            rel = entry["relation"]
            src = entry["source_idx"]
            tgt = entry["target_idx"]
            if rel == "none":
                none_filtered.append({
                    "source": src, "target": tgt,
                    "rough_related": (rough_related.get(src) == grp.anchor_idx),
                    "reason_for_none": entry["reason"],
                    "frames_used": [int(f) for f, _, _ in per_frame],
                })
                continue
            s_node = by_idx.get(src)
            t_node = by_idx.get(tgt)
            if s_node is None or t_node is None:
                continue
            edges.append({
                "source": src, "target": tgt, "relation": rel,
                "source_label": s_node.get("clip_label"),
                "target_label": t_node.get("clip_label"),
                "source_type": s_node.get("object_type"),
                "target_type": t_node.get("object_type"),
                "frames_used": [int(f) for f, _, _ in per_frame],
                "source_pass": "static_group_multiview",
                "reason": entry["reason"],
                "confidence": float(entry.get("confidence", 1.0) or 1.0),
            })

    # ── Stage 2 edge+relabel inference — orphan red-centric ─────────────
    # Same one-call relabel+edge pattern as Stage 1; this group's prompt
    # already shows any updated label streamed in by earlier groups.
    orphan_resolved: List[Dict] = []
    orphan_no_edge: List[Dict] = []

    for grp in k_groups:
        if not grp.visible_dynamics:
            continue
        key = (grp.static_idx, grp.frame)
        entry = k_images.get(key)
        if entry is None:
            logger.warning(
                f"[v7_8] Step K skip: orphan={grp.static_idx} f={grp.frame} "
                f"(image render failed)"
            )
            continue
        img_save, color_mapping = entry
        prompt = _build_red_centric_prompt(
            grp.static_idx, color_mapping, by_idx, floor_z, ceiling_z,
            dual_image=dual_image,
            with_relabel=True,
        )
        resp_path = None
        if save_responses and response_dir:
            resp_path = os.path.join(
                response_dir,
                f"response_orphan_s{grp.static_idx}_f{grp.frame}.txt",
            )
        gpt_image_arg = (
            [image_paths[grp.frame], img_save]
            if dual_image and 0 <= grp.frame < len(image_paths)
            else img_save
        )
        reply = _gpt_query(
            client, prompt, gpt_image_arg, model,
            response_save_path=resp_path,
            usage_label="edge_stage2",
        )
        parsed_entries, label_rows = parse_combined_response(
            reply or "", grp, set(color_mapping.keys()),
            open_vocab=open_vocab, conf_thresh=edge_conf_thresh,
        )
        _apply_relabel_streaming(label_rows, source_meta={
            "stage": "stage2_orphan",
            "seed_idx": int(grp.static_idx),
            "frame": int(grp.frame),
        })
        relabel_log["per_call_summary"].append({
            "stage": "stage2",
            "seed_idx": int(grp.static_idx),
            "frame": int(grp.frame),
            "labels_returned": len(label_rows),
            "objects_expected": len(color_mapping),
            "edges_returned": len(parsed_entries),
        })
        logger.info(
            f"[v7_8] Stage2 (relabel+edge): orphan={grp.static_idx} f={grp.frame} "
            f"→ labels={len(label_rows)}, edges={len(parsed_entries)}"
        )
        if not parsed_entries:
            orphan_no_edge.append({
                "seed_idx": grp.static_idx, "frame": grp.frame,
                "reason": "no meaningful edges",
            })
            continue
        seed_has_edge = False
        for entry in parsed_entries:
            rel = entry["relation"]
            src = entry["source_idx"]
            tgt = entry["target_idx"]
            if rel == "none":
                continue
            if src != grp.static_idx and tgt != grp.static_idx:
                continue
            s_node = by_idx.get(src)
            t_node = by_idx.get(tgt)
            if s_node is None or t_node is None:
                continue
            edges.append({
                "source": src, "target": tgt, "relation": rel,
                "source_label": s_node.get("clip_label"),
                "target_label": t_node.get("clip_label"),
                "source_type": s_node.get("object_type"),
                "target_type": t_node.get("object_type"),
                "frame_used": int(grp.frame),
                "source_pass": "orphan_spatial",
                "reason": entry["reason"],
                "confidence": float(entry.get("confidence", 1.0) or 1.0),
            })
            seed_has_edge = True
        if seed_has_edge:
            orphan_resolved.append({
                "seed_idx": grp.static_idx, "frame": grp.frame,
                "edges_generated": sum(
                    1 for e in parsed_entries
                    if e["source_idx"] == grp.static_idx
                    or e["target_idx"] == grp.static_idx
                ),
            })

    if keyframe_dir and k_metadata_groups:
        metadata_reasons = {
            int(entry["seed_idx"]): str(entry.get("reason", "unknown"))
            for entry in k_log.get("metadata_groups", [])
        }
        _write_debug_objects(
            os.path.join(keyframe_dir, "debug_object.txt"),
            k_metadata_groups,
            by_idx,
            reasons_by_seed=metadata_reasons,
        )

    for grp in k_metadata_groups:
        if not grp.visible_dynamics:
            continue
        prompt = _build_orphan_3d_prompt(
            grp, by_idx, floor_z, ceiling_z,
            open_vocab=open_vocab,
        )
        resp_path = None
        if save_responses and response_dir:
            resp_path = os.path.join(
                response_dir,
                f"response_orphan_3d_s{grp.static_idx}.txt",
            )
        reply = _gpt_query(
            client, prompt, None, model,
            response_save_path=resp_path,
            usage_label="edge_stage2_3d_only",
        )
        parsed_entries = parse_group_response(
            reply or "", grp,
            open_vocab=open_vocab, conf_thresh=edge_conf_thresh,
        )
        logger.info(
            f"[v7_8] Step K-3D: orphan={grp.static_idx} → "
            f"{len(parsed_entries)} edges with {len(grp.visible_dynamics)} candidates"
        )
        if not parsed_entries:
            orphan_no_edge.append({
                "seed_idx": grp.static_idx,
                "frame": None,
                "reason": "no meaningful 3D-only edges",
            })
            continue
        seed_has_edge = False
        for entry in parsed_entries:
            rel = entry["relation"]
            src = entry["source_idx"]
            tgt = entry["target_idx"]
            if rel == "none":
                continue
            if src != grp.static_idx and tgt != grp.static_idx:
                continue
            s_node = by_idx.get(src)
            t_node = by_idx.get(tgt)
            if s_node is None or t_node is None:
                continue
            edges.append({
                "source": src, "target": tgt, "relation": rel,
                "source_label": s_node.get("clip_label"),
                "target_label": t_node.get("clip_label"),
                "source_type": s_node.get("object_type"),
                "target_type": t_node.get("object_type"),
                "frame_used": None,
                "source_pass": "orphan_spatial_3d",
                "reason": entry["reason"],
                "confidence": float(entry.get("confidence", 1.0) or 1.0),
            })
            seed_has_edge = True
        if seed_has_edge:
            orphan_resolved.append({
                "seed_idx": grp.static_idx,
                "frame": None,
                "edges_generated": sum(
                    1 for e in parsed_entries
                    if e["source_idx"] == grp.static_idx
                    or e["target_idx"] == grp.static_idx
                ),
            })

    # ── Finalize relabel log: snapshot of merged labels per object ──────
    relabel_per_idx: Dict[int, Dict[str, Any]] = {}
    for idx, hits in relabel_acc.items():
        node = by_idx.get(int(idx))
        if node is None:
            continue
        relabel_per_idx[int(idx)] = {
            "final_label": node.get("clip_label"),
            "final_confidence": float(node.get("clip_label_confidence", 0.0) or 0.0),
            "n_observations": len(hits),
            "all_hits": hits,
        }
    relabel_log["per_idx"] = relabel_per_idx
    logger.info(
        f"[v7_8] Combined relabel+edge: {len(relabel_per_idx)} objects relabeled "
        f"across {len(relabel_log['per_call_summary'])} calls"
    )

    # ── Dedup ───────────────────────────────────────────────────────────
    edges_before = len(edges)
    canonical_map: Dict[str, Tuple[str, bool]] = {}
    if open_vocab:
        if use_gpt_canonicalize:
            phrases = [str(e.get("relation", "") or "") for e in edges]
            canonical_resp_path = (
                os.path.join(response_dir, "response_canonicalize.txt")
                if save_responses and response_dir
                else None
            )
            canonical_map = _canonicalize_relation_phrases_gpt(
                phrases, client, model, canonical_resp_path,
            )
            logger.info(
                f"[v7_8] Canonicalize: {len(set(phrases))} unique phrases → "
                f"{len({c for c, _ in canonical_map.values()})} canonical clusters"
            )
        edges, deduped_out = _dedup_edges_open_vocab(
            edges, canonical_map, one_per_pair=one_per_pair,
        )
    else:
        edges, deduped_out = _dedup_edges(edges)
    logger.info(
        f"[v7_8] Edge dedup ({'open' if open_vocab else 'closed'} vocab"
        f"{', one_per_pair' if open_vocab and one_per_pair else ''}): "
        f"{edges_before} → {len(edges)} (dropped {len(deduped_out)})"
    )

    # ── Selection log 저장 ──────────────────────────────────────────────
    if keyframe_dir:
        log_path = os.path.join(keyframe_dir, "selection_log.json")
        full_log = {
            "step_0_excluded": step0_excluded,
            "stage1_anchor_multiview": j_log,
            "stage2_orphan_top1": k_log,
            "stage2_no_relation": k_no_relation,
            "stage1_carryover": sorted(int(x) for x in stage1_carryover),
            "export_frames_legacy_setcover": export_frames,
            "relabel": relabel_log,
            "orphan_resolved": orphan_resolved,
            "orphan_no_edge": orphan_no_edge,
            "symmetric_deduped_out": deduped_out,
            "open_vocab_settings": {
                "open_vocab": open_vocab,
                "edge_conf_thresh": edge_conf_thresh,
                "dedup_semantic_gpt": use_gpt_canonicalize,
                "dedup_one_per_pair": one_per_pair,
            } if open_vocab else None,
            "canonical_map": (
                {k: {"canonical": v[0], "symmetric": v[1]} for k, v in canonical_map.items()}
                if canonical_map else None
            ),
        }
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(full_log, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"[v7_8] selection_log save failed: {e}")

    # Export the unique RGB / depth / pose triples for the downstream
    # scene-graph-update module. We use the EXPORT-path frame set computed
    # from the legacy selectors (NOT the new edge-path frames) so the
    # downstream module sees no change in frame distribution.
    if save_dir and (depth_paths is not None or poses_c2w is not None):
        if export_frames:
            try:
                rgbd_dir = os.path.join(save_dir, rgbd_export_subdir)
                rgbd_report = _export_keyframe_rgbd_for_next(
                    out_dir=rgbd_dir,
                    sample_indices=export_frames,
                    image_paths=image_paths,
                    depth_paths=depth_paths,
                    poses_c2w=poses_c2w,
                )
                logger.info(
                    f"[v7_8] RGB_D_for_next: saved "
                    f"rgb={rgbd_report['saved_rgb']}, "
                    f"depth={rgbd_report['saved_depth']}, "
                    f"poses={rgbd_report['saved_poses']} "
                    f"({len(export_frames)} unique frames, legacy set-cover) -> {rgbd_dir}"
                )
            except Exception as e:
                logger.warning(f"[v7_8] RGB_D_for_next export failed: {e}", exc_info=True)

    logger.info(
        f"[v7_8] Semantic edges final: {len(edges)} total, "
        f"none_filtered={len(none_filtered)}, "
        f"orphan_no_edge={len(orphan_no_edge)}, "
        f"k_no_relation={len(k_no_relation)}, "
        f"symmetric_dedup_dropped={len(deduped_out)}"
    )

    return {
        "edges": edges,
        "none_filtered": none_filtered,
        "unmatched_resolved": orphan_resolved,
        "unmatched_no_relation": orphan_no_edge + k_no_relation,
        "symmetric_deduped_out": deduped_out,
        "selection_log": {
            "step_0_excluded": step0_excluded,
            "stage1_anchor_multiview": j_log,
            "stage2_orphan_top1": k_log,
            "stage1_carryover": sorted(int(x) for x in stage1_carryover),
            "export_frames_legacy_setcover": export_frames,
            "relabel": relabel_log,
        },
    }
