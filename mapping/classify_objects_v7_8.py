"""
mapping/classify_objects_v7_8.py
=================================
v7_8 전용: Phase 10 classification 파이프라인.

vs v7_7
-------
1. **Trigger 변경**: margin (top1-top2) 기준 제거. 다음 OR 조건만 사용.
     - n_points < cfg.V7_8_PHASE10_NPOINTS_THRESH
     - clip_label is None / 빈 문자열
     - num_detections <= cfg.V7_8_PHASE10_NOBS_THRESH
     - YOLO label과 clip_label이 MLLM 기준 명확히 불일치
   → "GPT 검토 필요" 객체 5-15% 정도만 호출 (margin 30-40% 대비 절감).
2. **Single top-1 view query**:
     - dual_image=True 면 (raw, overlay) 1쌍을 GPT 에 전송
     - multi-view escalation 폐기 (단일 호출만 사용)
     - 결과 action ∈ {"remove", "valid"} — valid 면 best_label 로 항상 갱신
3. **Step C/D/G/H/I/J/K**: v7_7 그대로 사용 (격리, 코드 중복 없음).

기존 v7_7 모듈은 건드리지 않음. v7_8만 이 모듈 import.
"""

from __future__ import annotations

import json
import logging
import os
import time as _time
from typing import Dict, List, Optional, Set

import numpy as np

from mapping import config as cfg
from mapping.classify_objects import (
    _resolve_floor_ceiling,
    _apply_remove,
    _apply_filter_metadata,
    classify_static_dynamic,
)
# v7_7의 GPT 호출 로직 재사용 (격리: v7_7 파일 수정 안 함)
from mapping.classify_objects_v7_7 import _query_single_object_vision_v7_7

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# 1) v7_8 trigger: margin 무관 — n_points / label / observations 기반
# ════════════════════════════════════════════════════════════════════════════

def _is_suspicious_v7_8(obj: Dict) -> bool:
    """
    Margin 사용 안 함. 다음 OR 중 하나라도 해당하면 suspicious.

    - n_points 부족 → 작은 fragment / 노이즈 의심
    - clip_label 없음 → 라벨링 자체 실패
    - num_detections 적음 → 일시적 detection 의심 (instance contamination도 포함)
    """
    n_points = int(obj.get("n_points", 0) or 0)
    clip_label = (obj.get("clip_label") or "").strip()
    n_obs = int(obj.get("num_detections", 0) or 0)

    if n_points < cfg.V7_8_PHASE10_NPOINTS_THRESH:
        return True
    if not clip_label:
        return True
    if n_obs <= cfg.V7_8_PHASE10_NOBS_THRESH:
        return True
    return False


def _safe_json_array(text: str) -> List:
    """Parse a JSON array from a raw model reply, allowing fenced text."""
    if not text:
        return []
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`").strip()
        if s.lower().startswith("json"):
            s = s[4:].strip()
    start = s.find("[")
    end = s.rfind("]")
    if start >= 0 and end >= start:
        s = s[start:end + 1]
    parsed = json.loads(s)
    return parsed if isinstance(parsed, list) else []


def _query_label_mismatch_candidates_v7_8(
    nodes: List[Dict],
    client,
    model: str,
) -> Set[int]:
    """
    Text-only MLLM pass: find objects whose YOLO and CLIP labels are
    semantically implausible together. Used only to add filter candidates.
    """
    rows = []
    valid_indices = {int(n.get("index")) for n in nodes if "index" in n}
    for n in nodes:
        idx = int(n.get("index", -1))
        yolo_label = str(n.get("class_name") or "").strip()
        clip_label = str(n.get("clip_label") or "").strip()
        rows.append({
            "index": idx,
            "yolo_label": yolo_label if yolo_label else "none",
            "clip_label": clip_label if clip_label else "none",
        })

    prompt = f"""You are reviewing object labels from a 3D indoor mapping pipeline.
Each item has:
- index: object id
- yolo_label: detector hypothesis
- clip_label: Alpha-CLIP hypothesis using ScanNet200 class names

Return ONLY a JSON array of integer indices whose yolo_label and clip_label are
semantically very incompatible and should be manually checked by vision.

Be conservative:
- Do NOT flag close synonyms or parent/child variants, e.g. chair/armchair,
  cabinet/bathroom cabinet, table/desk, couch/sofa, bin/trash can.
- Do NOT flag broad but plausible alternatives.
- Do NOT flag entries where either label is "none" or empty; another rule
  already handles missing labels.
- Flag only clear contradictions, e.g. chair/sink, bed/window, pillow/toilet.

Objects:
{json.dumps(rows, ensure_ascii=False, indent=2)}

Output JSON array only, for example: [3, 12]
"""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You output valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=512,
        )
        reply = response.choices[0].message.content or "[]"
        parsed = _safe_json_array(reply)
    except Exception as e:
        logger.warning(f"[v7_8] label mismatch candidate query failed: {e}")
        return set()

    out: Set[int] = set()
    for x in parsed:
        try:
            idx = int(x)
        except Exception:
            continue
        if idx in valid_indices:
            node = next((n for n in nodes if int(n.get("index", -1)) == idx), None)
            if node is None:
                continue
            yolo_label = str(node.get("class_name") or "").strip().lower()
            clip_label = str(node.get("clip_label") or "").strip().lower()
            if yolo_label and yolo_label != "none" and clip_label and clip_label != "none":
                out.add(idx)
    return out


def _rule_filter_reasons_v7_8(obj: Dict) -> List[str]:
    reasons: List[str] = []
    n_points = int(obj.get("n_points", 0) or 0)
    clip_label = (obj.get("clip_label") or "").strip()
    n_obs = int(obj.get("num_detections", 0) or 0)
    if n_points < cfg.V7_8_PHASE10_NPOINTS_THRESH:
        reasons.append("low_points")
    if not clip_label:
        reasons.append("missing_clip_label")
    if n_obs <= cfg.V7_8_PHASE10_NOBS_THRESH:
        reasons.append("low_observations")
    return reasons


# ════════════════════════════════════════════════════════════════════════════
# 2) Adaptive view: single → 부족하면 multi
# ════════════════════════════════════════════════════════════════════════════

def _adaptive_query_v7_8(
    obj, client, keyframe_image_paths, obj_to_masks_by_str,
    floor_z, ceiling_z, model, filtering_mask_dir,
) -> Dict:
    """Single top-1 view validity query (multi-view escalation removed).

    The v7_7 vision query is invoked once with num_views=1 (top-1 keyframe).
    With dual_image=True it sends a (raw, overlay) pair; the raw is the
    primary perception source and the overlay only marks the target's
    location. The action set is now {"remove", "valid"}.
    """
    overlay_kwargs = dict(
        fill_alpha=cfg.V7_8_PHASE10_VALIDITY_FILL_ALPHA,
        contour_thickness=cfg.V7_8_PHASE10_VALIDITY_CONTOUR_THICK,
        small_area_px=cfg.V7_8_PHASE10_VALIDITY_SMALL_AREA_PX,
        small_alpha=cfg.V7_8_PHASE10_VALIDITY_SMALL_ALPHA,
        attach_raw_image=bool(cfg.V7_8_PHASE10_VALIDITY_DUAL_IMAGE),
        adaptive_thickness=bool(cfg.V7_8_PHASE10_VALIDITY_ADAPTIVE_THICK),
        max_adaptive_thickness=int(cfg.V7_8_PHASE10_VALIDITY_MAX_THICK),
        tiny_area_px=int(cfg.V7_8_PHASE10_VALIDITY_TINY_AREA_PX),
    )

    r = _query_single_object_vision_v7_7(
        obj, client, keyframe_image_paths, obj_to_masks_by_str,
        floor_z, ceiling_z, model,
        filtering_mask_dir=filtering_mask_dir,
        num_views=1,
        **overlay_kwargs,
    )
    r["v7_8_view_pass"] = "single_top1"
    return r


# ════════════════════════════════════════════════════════════════════════════
# 3) v7_8 suspicious filter — v7_8 trigger + adaptive view
# ════════════════════════════════════════════════════════════════════════════

def filter_suspicious_objects_v7_8(
    nodes: List[Dict],
    keyframe_image_paths: Dict[int, str],
    obj_to_masks: Optional[Dict] = None,
    mask_object_map: Optional[Dict] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
    world_points: Optional[np.ndarray] = None,
    floor_z: Optional[float] = None,
    ceiling_z: Optional[float] = None,
    filtering_mask_dir: Optional[str] = None,
) -> List[Dict]:
    from openai import OpenAI
    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    # obj_to_masks 정규화 (str key)
    obj_to_masks_by_str: Dict[str, List] = {}
    if obj_to_masks:
        for k, v in obj_to_masks.items():
            obj_to_masks_by_str[str(k)] = v
    elif mask_object_map:
        logger.info("[v7_8] obj_to_masks 미제공 → mask_object_map에서 역변환")
        for frame_idx, entries in mask_object_map.items():
            for entry in entries:
                m = entry[0]
                obj_id = entry[1]
                conf = entry[2] if len(entry) > 2 else 0.0
                key = str(obj_id)
                obj_to_masks_by_str.setdefault(key, []).append(
                    (frame_idx, m, conf)
                )

    floor_z, ceiling_z = _resolve_floor_ceiling(
        nodes, floor_z, ceiling_z, world_points,
    )

    # Suspicious 후보는 rule-based trigger 만으로 결정.
    # NOTE: 과거의 yolo/clip label-mismatch trigger 는 텍스트-only 추측이라
    # 시각 정보 없이 valid 객체를 false-positive 로 잡아 vision 단계에서
    # remove 시키는 부작용이 있어 제거. 라벨 정정은 edge 직전 relabel
    # pre-pass 에서 비파괴적으로 처리됨.
    candidate_reasons: Dict[int, List[str]] = {}
    for obj in nodes:
        reasons = _rule_filter_reasons_v7_8(obj)
        if reasons:
            candidate_reasons[int(obj["index"])] = reasons
    rule_indices = set(candidate_reasons.keys())

    suspicious_indices = set(candidate_reasons.keys())
    suspicious = [
        obj for obj in nodes
        if int(obj.get("index", -1)) in suspicious_indices
    ]

    if not suspicious:
        logger.info("[v7_8] No suspicious objects under v7_8 triggers.")
        return []

    logger.info(
        f"[v7_8] Suspicious: {len(suspicious)}/{len(nodes)} objects "
        f"(npts<{cfg.V7_8_PHASE10_NPOINTS_THRESH} OR no_label OR "
        f"n_obs<={cfg.V7_8_PHASE10_NOBS_THRESH}). "
        f"rule={len(rule_indices)}. Single top-1 view query (no multi-view escalation)."
    )

    results: List[Dict] = []
    for obj in suspicious:
        r = _adaptive_query_v7_8(
            obj, client, keyframe_image_paths, obj_to_masks_by_str,
            floor_z, ceiling_z, model, filtering_mask_dir,
        )
        r["v7_8_filter_reasons"] = candidate_reasons.get(int(r["index"]), [])
        results.append(r)
        logger.info(
            f"  [v7_8] obj={r['index']}: {r['action']} → {r['label']} "
            f"(conf={r.get('confidence', 0):.2f}, "
            f"reasons={r.get('v7_8_filter_reasons', [])})"
        )

    n_remove = sum(1 for r in results if r["action"] == "remove")
    n_valid  = sum(1 for r in results if r["action"] == "valid")
    logger.info(
        f"[v7_8] filter done: {len(results)} objects judged "
        f"(remove={n_remove}, valid={n_valid})"
    )
    return results


# ════════════════════════════════════════════════════════════════════════════
# 4) Phase 10 orchestrator
# ════════════════════════════════════════════════════════════════════════════

def run_classification_pipeline_v7_8(
    nodes_json_path: str,
    image_paths: Optional[List[str]] = None,
    mask_object_map: Optional[Dict] = None,
    obj_to_masks: Optional[Dict] = None,
    output_path: Optional[str] = None,
    api_key: Optional[str] = None,
    world_points: Optional[np.ndarray] = None,
    floor_z: Optional[float] = None,
    ceiling_z: Optional[float] = None,
    objects: Optional[List[Dict]] = None,
    save_dir: Optional[str] = None,
    depth_paths: Optional[List[str]] = None,
    poses_c2w: Optional[np.ndarray] = None,
) -> Dict:
    """v7_8 Phase 10 — v7_8 trigger + adaptive view; 나머지 단계는 v7_7과 동일."""
    from mapping.static_classifier import (
        annotate_footprints, find_floor_supported,
    )

    with open(nodes_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    nodes = data["objects"]

    if floor_z is None or ceiling_z is None:
        meta = (data.get("scene_meta") or {}).get("coord_align") or {}
        if floor_z is None:
            floor_z = meta.get("floor_z")
        if ceiling_z is None:
            ceiling_z = meta.get("ceiling_z")
        if floor_z is not None or ceiling_z is not None:
            logger.info(
                f"[v7_8] Loaded floor/ceiling from scene_meta: "
                f"floor={floor_z}, ceiling={ceiling_z}"
            )

    keyframe_paths = (
        {i: p for i, p in enumerate(image_paths)} if image_paths else {}
    )

    timings: Dict[str, float] = {}

    # ── Step A: v7_8 trigger + adaptive view 필터 ───────────────────────
    _t = _time.time()
    logger.info("=" * 50)
    logger.info("[v7_8] Step A: suspicious filter (n_points/label/n_obs trigger + adaptive view)")
    logger.info("=" * 50)

    filtering_mask_dir = (
        os.path.join(save_dir, "filtering_mask") if save_dir else None
    )
    filter_results = filter_suspicious_objects_v7_8(
        nodes=nodes, keyframe_image_paths=keyframe_paths,
        obj_to_masks=obj_to_masks, mask_object_map=mask_object_map,
        api_key=api_key,
        world_points=world_points, floor_z=floor_z, ceiling_z=ceiling_z,
        filtering_mask_dir=filtering_mask_dir,
    )

    # Action set: {"remove", "valid"}. For valid, ALWAYS overwrite clip_label
    # with the GPT-assigned best_label (no keep/relabel distinction).
    relabel_map = {
        r["index"]: r["label"]
        for r in filter_results
        if r["action"] == "valid" and r.get("label")
    }
    for obj in nodes:
        if obj["index"] in relabel_map:
            obj["clip_label"] = relabel_map[obj["index"]]
    _apply_filter_metadata(nodes, filter_results)
    timings["A_stage1_vision"] = _time.time() - _t

    # ── Step B: remove ──────────────────────────────────────────────────
    _t = _time.time()
    remove_indices = {
        r["index"] for r in filter_results if r["action"] == "remove"
    }
    nodes, objects = _apply_remove(nodes, objects, remove_indices)
    logger.info(
        f"[v7_8] Step B: {len(remove_indices)} removed → {len(nodes)} survivors"
    )
    timings["B_remove"] = _time.time() - _t

    # ── Step C-D: footprint + floor-supported (geometric) ───────────────
    _t = _time.time()
    floor_supported: set = set()
    blocked_by_map: Dict[int, List[int]] = {}
    if objects is not None:
        annotate_footprints(
            objects, alpha=cfg.ALPHASHAPE_ALPHA,
            min_points=cfg.FOOTPRINT_MIN_POINTS,
            jitter_std=cfg.FOOTPRINT_JITTER_STD, points_key="pcd",
        )
        obj_by_index = {o.get("index", i): o for i, o in enumerate(objects)}
        for node in nodes:
            ox = obj_by_index.get(node["index"])
            if ox is not None:
                node["footprint_poly"] = ox.get("footprint_poly")
                node["footprint_area"] = ox.get("footprint_area", 0.0)
                node["footprint_bounds"] = ox.get("footprint_bounds")
        timings["C_annotate_footprints"] = _time.time() - _t

        _t = _time.time()
        floor_supported, blocked_by_map = find_floor_supported(
            nodes, overlap_thresh=cfg.FOOTPRINT_OVERLAP_THRESH,
        )
        timings["D_find_floor_supported"] = _time.time() - _t
    else:
        logger.warning(
            "[v7_8] objects (with pcd) not provided — skipping structural filter."
        )
        floor_supported = {n["index"] for n in nodes}
        timings["C_annotate_footprints"] = 0.0
        timings["D_find_floor_supported"] = 0.0

    # ── Step G: static/dynamic GPT ──────────────────────────────────────
    _t = _time.time()
    logger.info("=" * 50)
    logger.info("[v7_8] Step G: static/dynamic classification (GPT)")
    logger.info("=" * 50)
    classify_results = classify_static_dynamic(
        nodes=nodes, floor_supported_indices=floor_supported,
        blocked_by_map=blocked_by_map, api_key=api_key,
        world_points=world_points, floor_z=floor_z, ceiling_z=ceiling_z,
    )

    classify_map = {r["index"]: r["type"] for r in classify_results}
    reason_map = {r["index"]: r.get("reason", "") for r in classify_results}
    tier_map = {r["index"]: r.get("tier_used") for r in classify_results}
    for obj in nodes:
        idx = obj["index"]
        obj["object_type"] = classify_map.get(idx, "unknown")
        obj["object_type_reason"] = reason_map.get(idx, "")
        obj["object_type_tier"] = tier_map.get(idx)
        obj["floor_supported"] = idx in floor_supported
        obj["blocked_by"] = blocked_by_map.get(idx)
    timings["G_stage2_classification"] = _time.time() - _t

    # ── Step H: rough relations (geometric) ─────────────────────────────
    _t = _time.time()
    logger.info("=" * 50)
    logger.info("[v7_8] Step H: rough spatial relations")
    logger.info("=" * 50)
    from mapping.relation_builder import build_rough_relations
    rough_children, rough_related, rel_edges = build_rough_relations(
        nodes, ceiling_z=ceiling_z if ceiling_z is not None else 2.5,
        overlap_thresh=cfg.REL_OVERLAP_THRESH,
        max_above=cfg.REL_MAX_ABOVE,
        z_tolerance=cfg.REL_Z_TOLERANCE,
        ceiling_exclude=cfg.REL_CEILING_EXCLUDE,
    )
    timings["H_rough_relations"] = _time.time() - _t

    in_bbox_map = {
        e["dynamic_idx"]: e.get("in_bbox", False) for e in rel_edges
    }
    for obj in nodes:
        idx = obj["index"]
        obj["rough_supports"] = rough_children.get(idx, [])
        obj["rough_related_static"] = rough_related.get(idx)
        obj["rough_in_bbox"] = in_bbox_map.get(idx, False)
        # NOTE: footprint_poly is intentionally KEPT past Step H so Step I/J/K
        # can use it for accurate xy_overlap (alphashape intersection rather
        # than the AABB rectangle approximation). It is popped just before the
        # JSON dump below since shapely Polygon objects are not JSON-serializable.
        obj.pop("footprint_bounds", None)

    # ── Step I/J/K: semantic edges (MLLM) ───────────────────────────────
    _t = _time.time()
    semantic_result: Dict = {
        "edges": [], "none_filtered": [],
        "unmatched_resolved": [], "unmatched_no_relation": [],
    }
    try:
        if image_paths and (obj_to_masks or mask_object_map):
            logger.info("=" * 50)
            logger.info("[v7_8] Step I/J/K: semantic edges (keyframe + MLLM)")
            logger.info("=" * 50)
            from mapping.semantic_edges_v7_8 import infer_semantic_edges_v7_8
            semantic_result = infer_semantic_edges_v7_8(
                nodes=nodes,
                rough_children=rough_children,
                rough_related=rough_related,
                obj_to_masks=obj_to_masks,
                image_paths=list(image_paths),
                floor_z=floor_z if floor_z is not None else 0.0,
                ceiling_z=ceiling_z if ceiling_z is not None else 2.5,
                save_dir=save_dir,
                api_key=api_key,
                model=getattr(cfg, "SEM_GPT_MODEL", "gpt-4o"),
                max_keyframes_per_group=cfg.SEM_MAX_KEYFRAMES_PER_GROUP,
                nearby_n_for_solo=getattr(cfg, "SEM_NEARBY_N_FOR_SOLO", 6),
                unmatched_closest_n=cfg.SEM_UNMATCHED_CLOSEST_N,
                background_labels=set(getattr(
                    cfg, "SEM_BACKGROUND_LABELS",
                    ("floor", "wall", "ceiling", "shower floor"),
                )),
                save_responses=cfg.SEM_SAVE_GPT_RESPONSES,
                depth_paths=list(depth_paths) if depth_paths is not None else None,
                poses_c2w=poses_c2w,
            )
        else:
            logger.info("[v7_8] Step I/J/K skipped (no image_paths / masks)")
    except Exception as e:
        logger.warning(
            f"[v7_8] Step I/J/K failed (skipped): {e}", exc_info=True,
        )
    timings["IJK_semantic_edges"] = _time.time() - _t

    edges_by_src: Dict[int, List[Dict]] = {}
    edges_by_tgt: Dict[int, List[Dict]] = {}
    for e in semantic_result.get("edges", []):
        edges_by_src.setdefault(int(e["source"]), []).append({
            "relation": e["relation"], "target": int(e["target"]),
            "frame": e.get("frame_used"), "pass": e.get("source_pass"),
        })
        edges_by_tgt.setdefault(int(e["target"]), []).append({
            "relation": e["relation"], "source": int(e["source"]),
            "frame": e.get("frame_used"), "pass": e.get("source_pass"),
        })
    for obj in nodes:
        idx = obj["index"]
        obj["semantic_edges_out"] = edges_by_src.get(idx, [])
        obj["semantic_edges_in"] = edges_by_tgt.get(idx, [])

    # ── 결과 저장 ───────────────────────────────────────────────────────
    if output_path is None:
        output_path = nodes_json_path.replace(".json", "_classified.json")

    surviving_indices = sorted(int(n["index"]) for n in nodes)
    removed_indices = sorted(int(i) for i in remove_indices)

    total = sum(timings.values())
    logger.info("=" * 60)
    logger.info("[v7_8] Phase 10 per-step timings:")
    for k, v in timings.items():
        pct = (v / total * 100) if total > 0 else 0.0
        logger.info(f"  {k:<28}: {v:7.2f}s  ({pct:5.1f}%)")
    logger.info(f"  {'TOTAL_phase10':<28}: {total:7.2f}s")
    logger.info("=" * 60)

    output_data = {
        "num_objects": len(nodes),
        "num_filtered": len(removed_indices),
        "num_static": sum(1 for o in nodes if o.get("object_type") == "static"),
        "num_dynamic": sum(1 for o in nodes if o.get("object_type") == "dynamic"),
        "surviving_indices": surviving_indices,
        "removed_indices": removed_indices,
        "objects": nodes,
        "filter_results": filter_results,
        "classification_results": classify_results,
        "rough_relation_edges": rel_edges,
        "semantic_edges": semantic_result.get("edges", []),
        "semantic_none_filtered": semantic_result.get("none_filtered", []),
        "semantic_unmatched_resolved": semantic_result.get(
            "unmatched_resolved", [],
        ),
        "semantic_unmatched_no_relation": semantic_result.get(
            "unmatched_no_relation", [],
        ),
        "phase10_timings": timings,
        "v7_8_meta": {
            "trigger": "n_points/label/n_obs (rule-based, no GPT label-mismatch)",
            "NPOINTS_THRESH": cfg.V7_8_PHASE10_NPOINTS_THRESH,
            "NOBS_THRESH": cfg.V7_8_PHASE10_NOBS_THRESH,
            "view_mode": "single_top1_dual_image",
            "actions": ["remove", "valid"],
        },
    }

    # Strip non-serializable fields (shapely Polygon) before dumping JSON.
    # footprint_poly was kept through Step I/J/K for accurate xy_overlap.
    for obj in nodes:
        obj.pop("footprint_poly", None)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    logger.info(f"[v7_8] Results saved → {output_path}")

    if save_dir and semantic_result.get("edges") is not None:
        try:
            sem_path = output_path.replace(
                "_nodes_classified.json", "_semantic_edges.json",
            )
            if sem_path == output_path:
                sem_path = output_path.replace(".json", "_semantic_edges.json")
            with open(sem_path, "w", encoding="utf-8") as f:
                json.dump({
                    "num_edges": len(semantic_result.get("edges", [])),
                    "edges": semantic_result.get("edges", []),
                    "none_filtered": semantic_result.get("none_filtered", []),
                    "unmatched_resolved": semantic_result.get(
                        "unmatched_resolved", [],
                    ),
                    "unmatched_no_relation": semantic_result.get(
                        "unmatched_no_relation", [],
                    ),
                }, f, indent=2, ensure_ascii=False)
            logger.info(f"[v7_8] Semantic edges saved → {sem_path}")
        except Exception as e:
            logger.warning(f"[v7_8] semantic_edges.json save failed: {e}")

    return output_data
