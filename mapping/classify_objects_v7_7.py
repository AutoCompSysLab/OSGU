"""
mapping/classify_objects_v7_7.py
=================================
v7_7 전용: Phase 10 classification 파이프라인의 개선 버전.

기존 mapping/classify_objects.py는 그대로 유지 (v7_5 등 다른 버전 사용).
v7_7만 이 모듈을 import. 격리 유지.

개선 3가지
----------
1. **Margin 기반 suspicious 트리거**: clip_margin (top1-top2) < 0.02면 모호로 간주.
2. **3D 수치 prompt 추가**: dims_cm, aspect_ratio, thinness 등 GPT가 모양 추론 가능.
3. **Multi-view crop 첨부**: clip_topk_frames의 상위 N장 (기본 3) 모두 GPT에 전송.
"""

from __future__ import annotations

import json
import logging
import os
import time as _time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# 기존 모듈에서 그대로 import (수정 X — 격리)
from mapping import classify_objects as _base
from mapping.classify_objects import (
    _encode_image_to_base64,
    _draw_red_highlight,
    _resolve_floor_ceiling,
    _normalize_label,
    _apply_remove,
    _apply_filter_metadata,
    classify_static_dynamic,
)

logger = logging.getLogger(__name__)


# ─────────────── v7_7 전용 임계 ──────────────────────────────────────────────
MARGIN_SUSPICIOUS_THRESH = 0.02     # clip_margin < 이 값이면 suspicious
NUM_VIEWS_FOR_QUERY      = 3        # GPT에 전송할 multi-view crop 개수


# ════════════════════════════════════════════════════════════════════════════
# 1) _prepare_object_info_v7_7  ─  기존 정보 + 3D dims 수치
# ════════════════════════════════════════════════════════════════════════════

def _prepare_object_info_v7_7(obj: Dict, floor_z: float = 0.0, ceiling_z: float = 0.0) -> Dict:
    """기존 _prepare_object_info에 3D 수치 추가:
      - dims_cm (가로/세로/높이, cm)
      - aspect_ratio (가장 긴 차원 / 가장 짧은 차원)
      - thinness (가장 짧은 차원, m) — 거울/액자 등 평면 객체 판별용
      - dominant_axis_z ('vertical'/'horizontal'/'tilted')
      - clip_margin
    """
    from mapping.static_classifier import get_z_extent
    info = _base._prepare_object_info(obj, floor_z, ceiling_z)

    bbox_min = obj.get("bbox_min")
    bbox_max = obj.get("bbox_max")
    if bbox_min and bbox_max:
        # XY dims from bbox; Z (dz) from robust pcd percentile (outlier safe).
        z_lo, z_hi = get_z_extent(obj)
        dx = float(bbox_max[0] - bbox_min[0])
        dy = float(bbox_max[1] - bbox_min[1])
        dz = float(z_hi - z_lo)
        dmax = max(dx, dy, dz)
        dmin = max(min(dx, dy, dz), 1e-6)
        info["dims_cm"] = [round(dx * 100, 1), round(dy * 100, 1), round(dz * 100, 1)]
        info["aspect_ratio"] = round(dmax / dmin, 2)
        info["thinness_m"] = round(min(dx, dy, dz), 4)
        # dominant axis: dz가 dx/dy보다 크면 vertical (서있는 객체), 작으면 horizontal (눕혀진 객체)
        if dz > 1.5 * max(dx, dy):
            dom = "vertical (tall, like cabinet/mirror/door)"
        elif max(dx, dy) > 1.5 * dz:
            dom = "horizontal (flat, like table/rug)"
        else:
            dom = "isotropic (cube-ish)"
        info["dominant_shape"] = dom
    else:
        info["dims_cm"] = None
        info["aspect_ratio"] = None
        info["thinness_m"] = None
        info["dominant_shape"] = None

    info["clip_margin"] = float(obj.get("clip_margin", 0.0))
    return info


# ════════════════════════════════════════════════════════════════════════════
# 2) _is_suspicious_v7_7  ─  base + margin trigger
# ════════════════════════════════════════════════════════════════════════════

def _is_suspicious_v7_7(obj: Dict, floor_z: float, ceiling_z: float) -> bool:
    """기존 suspicious 조건 + clip_margin 작으면 추가."""
    if _base._is_suspicious(obj, floor_z, ceiling_z):
        return True
    margin = float(obj.get("clip_margin", 1.0))
    if margin < MARGIN_SUSPICIOUS_THRESH:
        return True
    return False


# ════════════════════════════════════════════════════════════════════════════
# 3) _query_single_object_vision_v7_7  ─  multi-view + 3D 수치 prompt
# ════════════════════════════════════════════════════════════════════════════

def _query_single_object_vision_v7_7(
    obj: Dict,
    client,
    keyframe_image_paths: Dict[int, str],
    obj_to_masks_by_str: Dict[str, List],
    floor_z: float,
    ceiling_z: float,
    model: str,
    extra_context: Optional[str] = None,
    filtering_mask_dir: Optional[str] = None,
    num_views: int = NUM_VIEWS_FOR_QUERY,
    fill_alpha: float = 0.3,
    contour_thickness: int = 3,
    small_area_px: Optional[int] = None,
    small_alpha: float = 0.30,
    attach_raw_image: bool = False,
    adaptive_thickness: bool = False,
    max_adaptive_thickness: int = 3,
    tiny_area_px: Optional[int] = None,
) -> Dict:
    """기존 single-view 질의의 multi-view 확장.

    상위 num_views (기본 3)개의 keyframe에 mask highlight 후 모두 GPT에 전송.
    Prompt에 dims_cm / aspect_ratio / thinness / dominant_shape 추가 노출.
    """
    info = _prepare_object_info_v7_7(obj, floor_z, ceiling_z)
    obj_id_str = str(obj.get("id"))

    mask_entries = obj_to_masks_by_str.get(obj_id_str, [])
    mask_by_frame = {int(e[0]): np.asarray(e[1]) for e in mask_entries}
    topk_frames = list(obj.get("clip_topk_frames", []) or [])

    # 우선순위: clip_topk_frames 순서대로
    ordered_candidates: List[Tuple[int, np.ndarray]] = []
    for f in topk_frames:
        if int(f) in mask_by_frame:
            ordered_candidates.append((int(f), mask_by_frame[int(f)]))
    if not ordered_candidates and mask_entries:
        f0 = int(mask_entries[0][0])
        ordered_candidates.append((f0, np.asarray(mask_entries[0][1])))

    image_contents: List[Dict] = []
    frames_used: List[int] = []
    mask_pixel_ratios: List[float] = []

    if not ordered_candidates:
        logger.warning(f"    obj={info['index']}: no mask candidates — text-only query")
    else:
        for cand_idx, (frame_idx, mask) in enumerate(ordered_candidates[:num_views]):
            img_path = keyframe_image_paths.get(frame_idx)
            if not (img_path and os.path.exists(img_path)):
                logger.warning(f"    obj={info['index']} frame={frame_idx}: image path missing")
                continue
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                logger.warning(f"    obj={info['index']} frame={frame_idx}: cv2.imread failed")
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            target_mask = mask.astype(bool)
            if target_mask.shape[:2] != img_rgb.shape[:2]:
                h, w = img_rgb.shape[:2]
                target_mask = cv2.resize(
                    target_mask.astype(np.uint8), (w, h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            total_px = target_mask.shape[0] * target_mask.shape[1]
            mask_pixel_ratio = (
                float(target_mask.sum()) / float(total_px) if total_px else 0.0
            )
            mask_pixel_ratios.append(mask_pixel_ratio)
            highlighted = _draw_red_highlight(
                img_rgb, target_mask,
                alpha=fill_alpha,
                contour_thickness=contour_thickness,
                small_area_px=small_area_px,
                small_alpha=small_alpha,
                adaptive_thickness=adaptive_thickness,
                max_adaptive_thickness=max_adaptive_thickness,
                tiny_area_px=tiny_area_px,
            )

            if filtering_mask_dir:
                os.makedirs(filtering_mask_dir, exist_ok=True)
                save_path = os.path.join(
                    filtering_mask_dir,
                    f"obj_{info['index']}_frame_{frame_idx}_view{cand_idx}_red.jpg",
                )
            else:
                save_path = (
                    f"/tmp/v7_7_obj_{info['index']}_frame_{frame_idx}"
                    f"_view{cand_idx}_red.jpg"
                )
            cv2.imwrite(save_path, cv2.cvtColor(highlighted, cv2.COLOR_RGB2BGR))

            # attach_raw_image=True면 raw → overlay 순서로 둘 다 첨부.
            if attach_raw_image:
                image_contents.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{_encode_image_to_base64(img_path)}"},
                })
            image_contents.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{_encode_image_to_base64(save_path)}"},
            })
            frames_used.append(frame_idx)

    mask_cov_lines = "\n".join(
        f"  - view {i}: red region ≈ {r * 100:.2f}% of image"
        f" ({'TINY' if r and r < 0.005 else 'OK'})"
        for i, r in enumerate(mask_pixel_ratios)
    ) if mask_pixel_ratios else ""

    # 3D 수치 텍스트화 (no clip_label leakage — judge from raw + 3D only)
    dims_cm = info.get("dims_cm")
    dims_str = (
        f"{dims_cm[0]}×{dims_cm[1]}×{dims_cm[2]} cm  (X×Y×Z)"
        if dims_cm else "unknown"
    )

    extra_block = (
        f"\n\nAdditional structural context:\n{extra_context}" if extra_context else ""
    )

    # Single-view (top-1) only; multi-view escalation removed.
    if attach_raw_image:
        view_intro = """You are given ONE PAIR of views of an indoor scene
(gravity-aligned, Z=up):

  IMAGE 1 (raw)     : the original photo with NO annotations.
                      USE THIS to identify the target object.
  IMAGE 2 (overlay) : the SAME photo with a thin red contour around the
                      target region. USE THIS ONLY to locate where the
                      target is in the raw view.

CRITICAL: identify the object by looking at IMAGE 1 (raw) at the location
indicated by IMAGE 2's red contour. Do NOT identify the object from the
overlay alone — the red is just a position marker, not the object's color
or boundary."""
    else:
        view_intro = """You are given ONE view of an indoor scene
(gravity-aligned, Z=up). The target region is highlighted with a thin red
contour. The red mark is JUST a position marker — identify the object's
true color/texture/material/identity from the underlying photo, not the
red overlay itself."""

    text_prompt = f"""{view_intro}

===== Step 1: classify the marked region into one of =====
  (1a) Coherent furniture object             → VALID
  (1b) Small portable item                   → VALID
  (2)  Detection noise on a plain surface    → INVALID
  (3)  Wall / floor / ceiling fragment       → INVALID
  (4)  Partial sliver of a LARGER object     → INVALID
  (5)  Over-segmentation                     → INVALID

===== Step 2: HARD RULE — visual + 3D bbox cross-check =====
Two independent signals MUST agree for the object to be VALID:

  Signal 1 (visual): looking at the RAW view (not the overlay) at the
                     marked location, what real-world object does the
                     region show? What is the typical size of that object
                     class (in meters)?
  Signal 2 (3D)    : the bbox_dims below are the REAL measured size in
                     meters (X×Y×Z). Trust them as ground truth.

If Signal 1 and Signal 2 disagree by more than ~30%, OR if the bbox
dimensions are physically implausible for the visually-claimed object
(e.g., a 2 cm thick "pillow", a 5 cm wide "sofa", a "lamp" lying flat at
floor-level z), prefer is_valid_object=false.

The RAW view is your PRIMARY perception source. The overlay only marks
WHERE the target is, NOT what it is.

===== Scene context =====
  Floor z   : {floor_z:.2f} m
  Ceiling z : {ceiling_z:.2f} m  (room height = {ceiling_z - floor_z:.2f} m)

===== Object 3D measurements (real-world, ground truth) =====
  bbox_dims (X×Y×Z, cm) : {dims_str}
  thinness (min dim, m) : {info.get('thinness_m', 'n/a')}
  aspect_ratio          : {info.get('aspect_ratio', 'n/a')}  (max_dim / min_dim)
  dominant shape        : {info.get('dominant_shape', 'n/a')}
  distance to floor (m) : {info['dist_to_floor']}
  distance to ceiling   : {info['dist_to_ceiling']} m
  n_points              : {info['n_points']}
  num_detections        : {info['num_detections']}
{mask_cov_lines}{extra_block}

===== OUTPUT (JSON only, no other text) =====
{{
  "reasoning": "<3-5 sentences: WHAT you see in the RAW view at the marked
                location; WHAT the 3D bbox implies for that visual claim;
                ANY contradictions between visual appearance and 3D
                measurements (especially thinness, distance to floor, and
                aspect ratio)>",

  "interior_vs_exterior_distinct": <true | false>,
  "red_region_captures":           "<full | partial>",
  "likely_fragment_of":            "<wall | floor | ceiling | <nearby object> | none>",
  "full_object_visible_in_red":    <true | false>,
  "bbox_dims_consistent_with_typical_size": <true | false>,

  "is_valid_object": <true | false>,
  "best_label":      "<concise English noun phrase, 1-3 words, lowercase, or null if invalid>",
  "confidence":      <float 0.0-1.0>
}}

If is_valid_object=false, set best_label=null."""

    system_message = (
        "You are an expert 3D scene analyst tasked with judging whether a "
        "highlighted region in an indoor scene image is a coherent, "
        "physically-plausible standalone object — or whether it is noise, "
        "a fragment of background, or a sliver of a larger object.\n\n"
        "CORE PRINCIPLES (always follow):\n"
        "1. The RAW image is your PRIMARY perception source. The colored "
        "overlay (red contour) only marks WHERE the target region is — it "
        "does NOT tell you what the object is. Identify the object from "
        "the RAW view at the location indicated by the overlay.\n"
        "2. The 3D bbox dimensions are REAL-WORLD ground-truth measurements. "
        "Visual appearance can be misleading; bbox measurements cannot. "
        "Always cross-check your visual identification against the bbox "
        "dimensions. If the two contradict (e.g., a region that visually "
        "resembles a 'pillow' but is 2 cm thick lying flat at floor level), "
        "the contradiction is decisive evidence the region is NOT what it "
        "visually appears to be — prefer marking it INVALID.\n"
        "3. Reason BEFORE concluding. Write 3-5 sentences in the 'reasoning' "
        "field describing what you see in the raw view at the marked "
        "location, what the 3D bbox implies, and any contradictions, THEN "
        "fill the conclusion fields.\n\n"
        "Output strict JSON only."
    )

    messages_content = [{"type": "text", "text": text_prompt}] + image_contents

    logger.info(
        f"  [v7_7] Stage1.query obj={info['index']} id={str(obj.get('id', ''))[:8]} "
        f"→ attached_images={len(image_contents)}  frames={frames_used}"
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": messages_content},
            ],
            max_tokens=4096,
            temperature=0.3,
        )
        # Best-effort API usage record — never breaks inference on failure.
        try:
            from mapping import api_usage as _api_usage
            usage = getattr(response, "usage", None)
            if usage is not None:
                _api_usage.record(
                    model=model,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    label="validity_single_view",
                )
        except Exception:
            pass
        reply = response.choices[0].message.content.strip()
        if reply.startswith("```"):
            reply = reply.split("```")[1]
            if reply.startswith("json"):
                reply = reply[4:]
        # Tolerate trailing text after the JSON object.
        s = reply.strip()
        start, end = s.find("{"), s.rfind("}")
        if 0 <= start < end:
            s = s[start:end + 1]
        parsed = json.loads(s)

        reasoning        = str(parsed.get("reasoning", "") or "")
        is_valid         = bool(parsed.get("is_valid_object", True))
        best_label       = parsed.get("best_label")
        confidence       = float(parsed.get("confidence", 0.0) or 0.0)
        interior_distinct = bool(parsed.get("interior_vs_exterior_distinct", True))
        bbox_consistent   = bool(parsed.get("bbox_dims_consistent_with_typical_size", True))
        captures          = str(parsed.get("red_region_captures", "full")
                                or "full").strip().lower()
        full_visible      = bool(parsed.get("full_object_visible_in_red", True))
        fragment_of       = str(parsed.get("likely_fragment_of", "none")
                                or "none").strip().lower()

        # ── 5 surviving overrides — automatic invalid on self-contradiction ──
        BACKGROUND_FRAG = {
            "wall", "floor", "ceiling", "shower floor", "tile", "panel",
            "ceiling panel", "wall surface", "floor surface", "background",
        }
        override_reason = None
        if fragment_of in BACKGROUND_FRAG and is_valid:
            override_reason = f"background fragment ({fragment_of})"
            is_valid = False
        elif (not interior_distinct) and is_valid:
            override_reason = "interior identical to surrounding surface"
            is_valid = False
        elif captures == "partial" and is_valid:
            override_reason = "red_region_captures=partial"
            is_valid = False
        elif (not bbox_consistent) and is_valid:
            override_reason = "bbox_dims inconsistent with typical size"
            is_valid = False
        elif (
            fragment_of not in ("", "none", "null")
            and fragment_of not in BACKGROUND_FRAG
            and not full_visible
            and is_valid
        ):
            override_reason = f"partial of nearby {fragment_of}, full not visible"
            is_valid = False

        if override_reason:
            reasoning = f"[override: {override_reason}] | {reasoning[:200]}"

        # Action set: {remove, valid}. invalid → remove, otherwise → valid.
        if not is_valid or not best_label:
            action, label = "remove", None
        else:
            action, label = "valid", best_label.strip()

        return {
            "index": info["index"],
            "action": action,
            "label": label,
            "reason": reasoning,
            "confidence": confidence,
            "is_valid_object": is_valid,
            "frame_used": frames_used[0] if frames_used else None,
            "frames_used_v7_7": frames_used,
            "interior_vs_exterior_distinct": interior_distinct,
            "bbox_dims_consistent_with_typical_size": bbox_consistent,
            "red_region_captures": captures,
            "full_object_visible_in_red": full_visible,
            "likely_fragment_of": fragment_of,
        }
    except Exception as e:
        logger.warning(f"  [v7_7] Object {info['index']}: API error - {e}")
        # Fail-open: treat as valid with original label so removal isn't done
        # by accident from API failure. Downstream relabel pre-pass can still
        # update the label via vision.
        return {
            "index": info["index"],
            "action": "valid",
            "label": info["clip_label"],
            "reason": f"API error: {e}",
            "confidence": 0.0,
            "is_valid_object": True,
            "frame_used": frames_used[0] if frames_used else None,
            "frames_used_v7_7": frames_used,
            "interior_vs_exterior_distinct": True,
            "bbox_dims_consistent_with_typical_size": True,
            "red_region_captures": "full",
            "full_object_visible_in_red": True,
            "likely_fragment_of": "none",
        }


# ════════════════════════════════════════════════════════════════════════════
# 4) filter_suspicious_objects_v7_7  ─  use v7_7 query
# ════════════════════════════════════════════════════════════════════════════

def filter_suspicious_objects_v7_7(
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
    num_views: int = NUM_VIEWS_FOR_QUERY,
) -> List[Dict]:
    """v7_7 buying _is_suspicious + _query_single_object_vision."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    obj_to_masks_by_str: Dict[str, List] = {}
    if obj_to_masks:
        for k, v in obj_to_masks.items():
            obj_to_masks_by_str[str(k)] = v
    elif mask_object_map:
        logger.info("[v7_7] obj_to_masks 미제공 → mask_object_map에서 역변환")
        for frame_idx, entries in mask_object_map.items():
            for entry in entries:
                m, obj_id, conf = entry[0], entry[1], entry[2] if len(entry) > 2 else 0.0
                key = str(obj_id)
                obj_to_masks_by_str.setdefault(key, []).append((frame_idx, m, conf))

    floor_z, ceiling_z = _resolve_floor_ceiling(nodes, floor_z, ceiling_z, world_points)
    suspicious = [obj for obj in nodes if _is_suspicious_v7_7(obj, floor_z, ceiling_z)]

    if not suspicious:
        logger.info("[v7_7] No suspicious objects found.")
        return []

    logger.info(
        f"[v7_7] Found {len(suspicious)} suspicious (incl. low-margin) objects. "
        f"Querying GPT (multi-view × {num_views})... "
        f"(filtering_mask_dir={filtering_mask_dir})"
    )

    results = []
    for obj in suspicious:
        r = _query_single_object_vision_v7_7(
            obj, client, keyframe_image_paths, obj_to_masks_by_str,
            floor_z, ceiling_z, model,
            filtering_mask_dir=filtering_mask_dir,
            num_views=num_views,
        )
        results.append(r)
        logger.info(
            f"  [v7_7] Object {r['index']}: {r['action']} → {r['label']} "
            f"(conf={r['confidence']:.2f}, valid={r['is_valid_object']}, "
            f"mv={r.get('multi_view_agreement','?')}) - {r['reason']}"
        )
    return results


# ════════════════════════════════════════════════════════════════════════════
# 5) run_classification_pipeline_v7_7  ─  use v7_7 filter
# ════════════════════════════════════════════════════════════════════════════

def run_classification_pipeline_v7_7(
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
    num_views: int = NUM_VIEWS_FOR_QUERY,
) -> Dict:
    """v7_7 Phase 10 — base pipeline copy with v7_7 filter wired in."""
    from mapping import config as cfg
    from mapping.static_classifier import annotate_footprints, find_floor_supported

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
                f"[v7_7] Loaded floor/ceiling from scene_meta: "
                f"floor={floor_z}, ceiling={ceiling_z}"
            )

    keyframe_paths = (
        {i: p for i, p in enumerate(image_paths)} if image_paths else {}
    )

    phase7_timings: Dict[str, float] = {}
    _t = _time.time()

    logger.info("=" * 50)
    logger.info("[v7_7] Step A: Stage 1 — suspicious filtering (margin + multi-view)")
    logger.info("=" * 50)

    filtering_mask_dir = (
        os.path.join(save_dir, "filtering_mask") if save_dir else None
    )
    filter_results = filter_suspicious_objects_v7_7(
        nodes=nodes, keyframe_image_paths=keyframe_paths,
        obj_to_masks=obj_to_masks, mask_object_map=mask_object_map,
        api_key=api_key,
        world_points=world_points, floor_z=floor_z, ceiling_z=ceiling_z,
        filtering_mask_dir=filtering_mask_dir,
        num_views=num_views,
    )

    relabel_map = {
        r["index"]: r["label"]
        for r in filter_results
        if r["action"] == "relabel" and r.get("label")
    }
    for obj in nodes:
        if obj["index"] in relabel_map:
            obj["clip_label"] = relabel_map[obj["index"]]
    _apply_filter_metadata(nodes, filter_results)
    phase7_timings["A_stage1_vision"] = _time.time() - _t

    _t = _time.time()
    remove_indices = {r["index"] for r in filter_results if r["action"] == "remove"}
    nodes, objects = _apply_remove(nodes, objects, remove_indices)
    logger.info(f"[v7_7] Step B: {len(remove_indices)} removed → {len(nodes)} survivors")
    phase7_timings["B_remove"] = _time.time() - _t

    _t = _time.time()
    floor_supported = set()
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
        phase7_timings["C_annotate_footprints"] = _time.time() - _t

        _t = _time.time()
        floor_supported, blocked_by_map = find_floor_supported(
            nodes, overlap_thresh=cfg.FOOTPRINT_OVERLAP_THRESH,
        )
        phase7_timings["D_find_floor_supported"] = _time.time() - _t
    else:
        logger.warning("[v7_7] objects (with pcd) not provided — skipping structural filter.")
        floor_supported = {n["index"] for n in nodes}
        phase7_timings["C_annotate_footprints"] = 0.0
        phase7_timings["D_find_floor_supported"] = 0.0

    _t = _time.time()
    logger.info("=" * 50)
    logger.info("[v7_7] Step G: Stage 2 — static/dynamic classification")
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
    phase7_timings["G_stage2_classification"] = _time.time() - _t

    _t = _time.time()
    logger.info("=" * 50)
    logger.info("[v7_7] Step H: Rough spatial relations")
    logger.info("=" * 50)

    from mapping.relation_builder import build_rough_relations
    rough_children, rough_related, rel_edges = build_rough_relations(
        nodes, ceiling_z=ceiling_z if ceiling_z is not None else 2.5,
        overlap_thresh=cfg.REL_OVERLAP_THRESH,
        max_above=cfg.REL_MAX_ABOVE,
        z_tolerance=cfg.REL_Z_TOLERANCE,
        ceiling_exclude=cfg.REL_CEILING_EXCLUDE,
    )
    phase7_timings["H_rough_relations"] = _time.time() - _t

    in_bbox_map = {e["dynamic_idx"]: e.get("in_bbox", False) for e in rel_edges}
    for obj in nodes:
        idx = obj["index"]
        obj["rough_supports"]       = rough_children.get(idx, [])
        obj["rough_related_static"] = rough_related.get(idx)
        obj["rough_in_bbox"]        = in_bbox_map.get(idx, False)
        obj.pop("footprint_poly", None)
        obj.pop("footprint_bounds", None)

    _t = _time.time()
    semantic_result: Dict = {
        "edges": [], "none_filtered": [],
        "unmatched_resolved": [], "unmatched_no_relation": [],
    }
    try:
        if image_paths and (obj_to_masks or mask_object_map):
            logger.info("=" * 50)
            logger.info("[v7_7] Step I/J/K: Semantic edges (keyframe + MLLM)")
            logger.info("=" * 50)
            from mapping.semantic_edges import infer_semantic_edges
            semantic_result = infer_semantic_edges(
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
            )
        else:
            logger.info("[v7_7] Step I/J/K skipped (no image_paths / masks)")
    except Exception as e:
        logger.warning(f"[v7_7] Step I/J/K failed (skipped): {e}", exc_info=True)
    phase7_timings["IJK_semantic_edges"] = _time.time() - _t

    edges_by_src: Dict[int, List[Dict]] = {}
    edges_by_tgt: Dict[int, List[Dict]] = {}
    for e in semantic_result.get("edges", []):
        edges_by_src.setdefault(int(e["source"]), []).append(
            {"relation": e["relation"], "target": int(e["target"]),
             "frame": e.get("frame_used"), "pass": e.get("source_pass")}
        )
        edges_by_tgt.setdefault(int(e["target"]), []).append(
            {"relation": e["relation"], "source": int(e["source"]),
             "frame": e.get("frame_used"), "pass": e.get("source_pass")}
        )
    for obj in nodes:
        idx = obj["index"]
        obj["semantic_edges_out"] = edges_by_src.get(idx, [])
        obj["semantic_edges_in"]  = edges_by_tgt.get(idx, [])

    if output_path is None:
        output_path = nodes_json_path.replace(".json", "_classified.json")

    surviving_indices = sorted(int(n["index"]) for n in nodes)
    removed_indices = sorted(int(i) for i in remove_indices)

    total_phase7 = sum(phase7_timings.values())
    logger.info("=" * 60)
    logger.info("[v7_7] Phase 10 per-step timings:")
    for k, v in phase7_timings.items():
        pct = (v / total_phase7 * 100) if total_phase7 > 0 else 0.0
        logger.info(f"  {k:<28}: {v:7.2f}s  ({pct:5.1f}%)")
    logger.info(f"  {'TOTAL_phase10':<28}: {total_phase7:7.2f}s")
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
        "semantic_edges":             semantic_result.get("edges", []),
        "semantic_none_filtered":     semantic_result.get("none_filtered", []),
        "semantic_unmatched_resolved": semantic_result.get("unmatched_resolved", []),
        "semantic_unmatched_no_relation": semantic_result.get("unmatched_no_relation", []),
        "phase7_timings":             phase7_timings,
        "v7_7_meta":                  {
            "MARGIN_SUSPICIOUS_THRESH": MARGIN_SUSPICIOUS_THRESH,
            "NUM_VIEWS_FOR_QUERY":      num_views,
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    logger.info(f"[v7_7] Results saved → {output_path}")

    if save_dir and semantic_result.get("edges") is not None:
        try:
            sem_path = output_path.replace("_nodes_classified.json", "_semantic_edges.json")
            if sem_path == output_path:
                sem_path = output_path.replace(".json", "_semantic_edges.json")
            with open(sem_path, "w", encoding="utf-8") as f:
                json.dump({
                    "num_edges": len(semantic_result.get("edges", [])),
                    "edges": semantic_result.get("edges", []),
                    "none_filtered": semantic_result.get("none_filtered", []),
                    "unmatched_resolved": semantic_result.get("unmatched_resolved", []),
                    "unmatched_no_relation": semantic_result.get("unmatched_no_relation", []),
                }, f, indent=2, ensure_ascii=False)
            logger.info(f"[v7_7] Semantic edges saved → {sem_path}")
        except Exception as e:
            logger.warning(f"[v7_7] semantic_edges.json save failed: {e}")

    return output_data
