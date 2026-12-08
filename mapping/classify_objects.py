"""
mapping/classify_objects.py
============================
Static(Anchor) / Dynamic 객체 분류 + 의심 객체 필터링.
ChatGPT API (GPT-4o) 사용.

사용법:
  python -m mapping.classify_objects --nodes_json <path> --image_dir <path> --output <path>
  또는 v7_1 파이프라인에서 import하여 사용
"""

import base64
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _encode_image_to_base64(image_path: str) -> str:
    """이미지 파일을 base64 문자열로 변환."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _draw_bbox_on_image(image: np.ndarray, bbox_min_2d, bbox_max_2d, color=(0, 255, 0), thickness=3) -> np.ndarray:
    """이미지에 bbox 그리기."""
    img = image.copy()
    cv2.rectangle(img, (int(bbox_min_2d[0]), int(bbox_min_2d[1])),
                  (int(bbox_max_2d[0]), int(bbox_max_2d[1])), color, thickness)
    return img


def _draw_mask_on_image(image: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha=0.4) -> np.ndarray:
    """이미지에 mask overlay 그리기."""
    img = image.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    img[mask] = img[mask] * (1 - alpha) + color_arr * alpha
    return np.clip(img, 0, 255).astype(np.uint8)


def _draw_red_highlight(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.3,
    contour_thickness: int = 3,
    small_area_px: Optional[int] = None,
    small_alpha: float = 0.30,
    adaptive_thickness: bool = False,
    max_adaptive_thickness: int = 3,
    tiny_area_px: Optional[int] = None,
) -> np.ndarray:
    """Translucent red fill + red contour to highlight `mask` (RGB in/out).

    `alpha` should stay low so the underlying texture remains readable while the
    region is still tinted enough for a vision model to localize. The contour
    line carries most of the targeting signal — when `adaptive_thickness=True`,
    the line thickness scales with sqrt(mask_area) and is clamped to
    [1, max_adaptive_thickness], so small objects don't get drowned by a thick
    border and large objects don't get an overpowering one. With
    `adaptive_thickness=False` the legacy fixed `contour_thickness` is used.

    `small_area_px` triggers `small_alpha` for very small masks (a thin contour
    alone can be missed in busy scenes — a slightly higher fill compensates).

    `tiny_area_px`: when set and area < tiny_area_px, the contour is omitted
    entirely (relies on fill only) — even a 1-px line can blanket a tiny mask.
    """
    red = (255, 0, 0)
    area = int(mask.sum())
    eff_alpha = alpha
    if small_area_px is not None and area < int(small_area_px):
        eff_alpha = small_alpha
    if eff_alpha > 0:
        out = _draw_mask_on_image(image, mask, color=red, alpha=eff_alpha)
    else:
        out = image.copy()

    if tiny_area_px is not None and area < int(tiny_area_px):
        return out  # skip contour for very tiny masks

    if adaptive_thickness and area > 0:
        # sqrt(area) / 50 grows with the linear extent of the mask.
        # 2500 px (~50px wide) -> 1, 10000 -> 2, 22500 -> 3, capped at max.
        t = max(1, min(int(max_adaptive_thickness),
                       int(round((area ** 0.5) / 50.0))))
    else:
        t = max(1, int(contour_thickness))

    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(out, contours, -1, red, t)
    return out


def _prepare_object_info(obj: Dict, floor_z: float = 0.0, ceiling_z: float = 0.0) -> Dict:
    """nodes.json의 object에서 분류에 필요한 정보만 추출.
    좌표계: gravity-aligned (Z=up) 가정 — mapping.coord_align로 로더에서 사전 정렬됨.

    z 관련 필드 (dz dim, dist_to_floor/ceiling) 는 robust pcd percentile
    (z_min_robust/z_max_robust) 우선, bbox z fallback. xy dim 은 bbox 그대로.
    """
    from mapping.static_classifier import get_z_extent
    bbox_min = obj.get("bbox_min")
    bbox_max = obj.get("bbox_max")
    volume = None
    dims = [0, 0, 0]
    z_lo = z_hi = None
    if bbox_min and bbox_max:
        # XY dims from bbox; Z dims use robust extent.
        z_lo, z_hi = get_z_extent(obj)
        dims = [
            bbox_max[0] - bbox_min[0],
            bbox_max[1] - bbox_min[1],
            z_hi - z_lo,
        ]
        volume = dims[0] * dims[1] * dims[2]

    return {
        "index": obj["index"],
        "clip_label": obj.get("clip_label", "N/A"),
        "clip_confidence": obj.get("clip_confidence", 0.0),
        "n_points": obj.get("n_points", 0),
        "num_detections": obj.get("num_detections", 0),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "bbox_dims": [round(d, 4) for d in dims],
        "bbox_volume": round(volume, 6) if volume else None,
        "dist_to_floor": round(z_lo - floor_z, 4) if z_lo is not None else None,
        "dist_to_ceiling": round(ceiling_z - z_hi, 4) if z_hi is not None else None,
    }


def _percentile_rank(value: float, arr: List[float]) -> int:
    """value가 arr 내에서 몇 percentile인지 (0~100 정수).
    0 = smallest in scene, 100 = largest in scene.
    """
    if not arr:
        return 0
    n = len(arr)
    return int(round(100.0 * sum(x <= value for x in arr) / n))


def _compute_scene_stats(candidates: List[Dict], infos: List[Dict]) -> Dict:
    """Stage 2 후보 그룹 내 scene-relative 통계.

    candidates : 원본 obj (footprint_area 보유)
    infos      : _prepare_object_info 결과 (bbox_volume, bbox_dims 보유)

    Returns dict with raw arrays (for percentile rank computation) and
    quartile tuples (for prompt reference).
    """
    vols = [i["bbox_volume"] for i in infos if i["bbox_volume"]]
    fps = [float(o.get("footprint_area") or 0.0) for o in candidates]
    dzs = [i["bbox_dims"][2] for i in infos]

    def _q(a):
        if not a:
            return (0.0, 0.0, 0.0)
        arr = np.asarray(a, dtype=float)
        return (
            float(np.percentile(arr, 25)),
            float(np.percentile(arr, 50)),
            float(np.percentile(arr, 75)),
        )

    return {
        "vols": vols, "fps": fps, "dzs": dzs,
        "v_q": _q(vols), "f_q": _q(fps), "h_q": _q(dzs),
        "n": len(candidates),
    }


def _inject_scene_ranks(
    infos: List[Dict], candidates: List[Dict], stats: Dict
) -> None:
    """info에 volume_pct / footprint_pct / height_pct 를 in-place 주입.
    Stage 2 판단에 불필요한 필드는 동시에 drop (프롬프트 노이즈 감소).
    """
    for info, obj in zip(infos, candidates):
        info["volume_pct"] = _percentile_rank(info["bbox_volume"] or 0.0, stats["vols"])
        info["footprint_pct"] = _percentile_rank(
            float(obj.get("footprint_area") or 0.0), stats["fps"]
        )
        info["height_pct"] = _percentile_rank(info["bbox_dims"][2], stats["dzs"])
        for k in ("clip_confidence", "dist_to_floor", "dist_to_ceiling",
                  "num_detections", "bbox_min", "bbox_max"):
            info.pop(k, None)


def _build_classification_prompt(
    infos: List[Dict], stats: Dict, floor_z: float, ceiling_z: float
) -> str:
    """Stage 2 classification 프롬프트 (soft hierarchy + scene-relative percentiles)."""
    v25, v50, v75 = stats["v_q"]
    f25, f50, f75 = stats["f_q"]
    h25, h50, h75 = stats["h_q"]
    N = stats["n"]
    room_h = ceiling_z - floor_z

    objects_text = json.dumps(infos, indent=2, ensure_ascii=False)

    return f"""You classify floor-supported indoor objects as STATIC (fixed furniture / anchor)
or DYNAMIC (portable item). Use the SOFT HIERARCHY below.

## Pre-filter
All candidates are already floor-supported (resting directly on the floor;
no other object is beneath them in XY footprint).

## Scene Context (units: meters, gravity-aligned, Z=up, floor ≈ 0)
- Floor z   : {floor_z:.2f} m
- Ceiling z : {ceiling_z:.2f} m  (room height ≈ {room_h:.2f} m)
- Total floor-supported candidates: {N}

## Input Field Semantics
Each candidate JSON entry contains:
- `clip_label`   : CLIP's predicted label (may be wrong; verify with other fields)
- `bbox_dims`    : [dx, dy, dz] in meters (dz = height)
- `bbox_volume`  : dx * dy * dz in m³ (absolute)
- `n_points`     : number of 3D points (detection density)
- `volume_pct`   : THIS object's volume percentile among candidates in THIS scene
                   (0 = smallest in scene, 100 = largest in scene)
- `footprint_pct`: same idea for XY footprint area (m²)
- `height_pct`   : same idea for bbox height dz (m)

Use percentiles as scene-adaptive size signals — a 0.2 m³ object may be "big"
in a bathroom but "small" in a living room. Percentiles normalize that.

## Scene-relative Distributions (reference; candidates already carry their own percentiles)
- volume    (m³) : P25={v25:.3f}  P50={v50:.3f}  P75={v75:.3f}
- footprint (m²) : P25={f25:.3f}  P50={f50:.3f}  P75={f75:.3f}
- height_dz (m)  : P25={h25:.2f}  P50={h50:.2f}  P75={h75:.2f}

## Decision Hierarchy (soft)

### Tier 1 — clip_label semantics (PRIMARY, soft/categorical)
Match `clip_label` to the example lists below by SEMANTIC CATEGORY, not literal
string. Variants and compounds count: "desk chair" → chair category → STATIC;
"floor lamp" → lamp category → DYNAMIC; "loveseat" → sofa category → STATIC.

- FURNITURE category — CORE NATURE: "large, heavy, fixed indoor objects
  that anchor a room". The list below is NOT exhaustive — use your world
  knowledge to include ANY label that fits this nature (synonyms, variants,
  regional names, or other heavy/fixed indoor items not listed).
    Prototype examples: sofa, table, cabinet, bed, bathtub, refrigerator
    → STATIC tendency

- PORTABLE-ITEM category — CORE NATURE: "small, light, easily moved items
  that sit on top of furniture or the floor". The list below is NOT
  exhaustive — use your world knowledge to include ANY label that fits
  this nature (synonyms, variants, or other portable objects not listed).
    Prototype examples: pillow, cup, book, lamp, vase
    → DYNAMIC tendency

- BACKGROUND / AMBIGUOUS / OOV: floor, wall, ceiling, shower floor, N/A,
  or labels that don't fit either core nature above
    → defer to Tier 2

### Tier 2 — scene-relative geometry (SECONDARY)
Use the `*_pct` fields (percentiles in THIS scene).
- STATIC cue  : volume_pct ≥ 50  AND  footprint_pct ≥ 50  AND  height_pct ≥ 30
- DYNAMIC cue : volume_pct ≤ 30  AND  footprint_pct ≤ 30
- In between  : no strong geometric signal → lean on Tier 1

### Coherence check — symmetric geometry override
When Tier 1 and Tier 2 STRONGLY disagree, GEOMETRY WINS:

- Label looks like FURNITURE, BUT volume_pct < 10 AND footprint_pct < 10
    → fragment / partial detection → DYNAMIC (tier_used="conflict")
    → reason: "label=<x> but tiny in this scene (vol_pct=<v>, fp_pct=<f>) — likely partial"

- Label looks like PORTABLE item, BUT volume_pct > 80 AND footprint_pct > 80
    → CLIP likely mislabeled (e.g. sofa fabric → pillow) → STATIC (tier_used="conflict")
    → reason: "label=<x> but furniture-scale (vol_pct=<v>, fp_pct=<f>) — likely mislabel"

- BACKGROUND label (floor/wall/ceiling):
    * volume_pct ≥ 80 AND footprint_pct ≥ 80 → STATIC (scene boundary element)
    * otherwise                              → DYNAMIC (isolated fragment)

Otherwise (label and geometry agree, or one is clear and the other ambiguous):
  → follow Tier 1 when label is a clear furniture/portable category → tier_used=1
  → follow Tier 2 when Tier 1 deferred (OOV / background / ambiguous) → tier_used=2

## Input (candidates with percentile ranks attached)
{objects_text}

## Output
Respond with ONLY a JSON array, one entry per input in the same order:
[
  {{"index": <int>, "type": "static"|"dynamic",
    "tier_used": 1|2|"conflict",
    "reason": "brief grounded reason, cite label and/or percentiles"}},
  ...
]
"""


def _load_scannet200_classes() -> List[str]:
    """scannet200_classes.txt 로드."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scannet200_classes.txt")
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def _normalize_label(gpt_label: str, scannet200: List[str]) -> str:
    """GPT가 답한 라벨을 scannet200 클래스로 정규화."""
    if not gpt_label:
        return gpt_label
    if gpt_label in scannet200:
        return gpt_label
    # 부분 매칭
    gpt_lower = gpt_label.lower()
    for cls in scannet200:
        if cls.lower() == gpt_lower or cls.lower() in gpt_lower or gpt_lower in cls.lower():
            return cls
    return gpt_label


def _resolve_floor_ceiling(
    nodes: List[Dict],
    floor_z: Optional[float] = None,
    ceiling_z: Optional[float] = None,
    world_points: Optional[np.ndarray] = None,
    floor_pct: float = 0.5,
    ceiling_pct: float = 99.5,
):
    """우선순위:
      1. floor_z, ceiling_z 명시 (coord_align에서 이미 계산한 값 그대로 전달)
      2. world_points percentile (직접 계산, fallback)
      3. nodes bbox z percentile (마지막 fallback)
    """
    if floor_z is not None and ceiling_z is not None:
        logger.info(
            f"Floor/ceiling from caller (coord_align): "
            f"floor_z={floor_z:.3f}, ceiling_z={ceiling_z:.3f}, "
            f"room_height={ceiling_z - floor_z:.3f}m"
        )
        return float(floor_z), float(ceiling_z)

    if world_points is not None:
        pts = np.asarray(world_points).reshape(-1, 3)
        valid = np.isfinite(pts).all(axis=-1) & (np.linalg.norm(pts, axis=-1) > 0)
        z = pts[valid][:, 2]
        if len(z) > 0:
            f_z = float(np.percentile(z, floor_pct))
            c_z = float(np.percentile(z, ceiling_pct))
            logger.info(
                f"Floor/ceiling from world_points percentile: "
                f"floor_z={f_z:.3f}, ceiling_z={c_z:.3f}"
            )
            return f_z, c_z

    z_mins = [obj["bbox_min"][2] for obj in nodes if obj.get("bbox_min")]
    z_maxs = [obj["bbox_max"][2] for obj in nodes if obj.get("bbox_max")]
    f_z = float(np.percentile(z_mins, 1)) if z_mins else 0.0
    c_z = float(np.percentile(z_maxs, 99)) if z_maxs else 0.0
    logger.info(
        f"Floor/ceiling from bbox (final fallback): floor_z={f_z:.3f}, ceiling_z={c_z:.3f}"
    )
    return f_z, c_z


def _is_suspicious(obj: Dict, floor_z: float, ceiling_z: float) -> bool:
    """의심 객체 후보 판단 (gravity-aligned, Z=up).

    라벨 체크는 clip_label 과 class_name(YOLO 원본) 을 함께 본다.
    둘 중 하나라도 비어있으면 suspicious — GPT vision 으로 확인.
    """
    clip = obj.get("clip_label", "N/A")
    class_name = obj.get("class_name")
    bbox_min = obj.get("bbox_min")
    bbox_max = obj.get("bbox_max")
    n_pts = obj.get("n_points", 0)
    n_det = obj.get("num_detections", 0)

    def _empty(v):
        return v is None or v in ("N/A", "none", "")

    # 1. 라벨 없음 — clip_label 또는 class_name 둘 중 하나라도 비면 suspicious
    if _empty(clip) or _empty(class_name):
        return True
    # 노이즈
    if n_pts < 50 or n_det < 2:
        return True

    if bbox_min and bbox_max:
        dx = bbox_max[0] - bbox_min[0]
        dy = bbox_max[1] - bbox_min[1]
        dz = bbox_max[2] - bbox_min[2]
        # 2. 바닥 근처 (전체가 바닥에 들러붙음)
        if bbox_max[2] < floor_z + 0.15:
            return True
        # 3. 천장 근처
        if bbox_min[2] > ceiling_z - 0.15:
            return True
        # 4. 벽에 걸린 것 (얇고 큼)
        if min(dx, dy, dz) < 0.1 and max(dx, dy, dz) > 0.3:
            return True
    return False


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1: 의심 객체 필터링
# ══════════════════════════════════════════════════════════════════════════════

def _query_single_object_vision(
    obj: Dict,
    client,
    keyframe_image_paths: Dict[int, str],
    obj_to_masks_by_str: Dict[str, List],
    floor_z: float,
    ceiling_z: float,
    model: str,
    extra_context: Optional[str] = None,
    filtering_mask_dir: Optional[str] = None,
) -> Dict:
    """단일 객체 키프레임 vision 질의 → keep/relabel/remove 판정.

    Stage 1과 Stage 1.5 Step F가 공용으로 호출.
    obj_to_masks_by_str : {str(uuid): [(frame_idx, mask, conf), ...]}
                          — v7_1의 obj_to_masks를 str-key로 정규화한 것.
    filtering_mask_dir  : 하이라이트 이미지 저장 폴더. None이면 /tmp 사용.
    extra_context       : Stage 1.5에서 구조 맥락(floor_supported, blockers 등) 주입용.
    """
    info = _prepare_object_info(obj, floor_z, ceiling_z)
    obj_id_str = str(obj.get("id"))

    # obj_to_masks 에서 이 객체의 마스크 리스트 조회
    mask_entries = obj_to_masks_by_str.get(obj_id_str, [])
    # frame_idx → mask 조회용 dict (obj_to_masks는 점수 정렬 안 됨)
    mask_by_frame = {int(e[0]): np.asarray(e[1]) for e in mask_entries}

    # clip_topk_frames는 visibility/coverage 점수 내림차순 → 이 순서로 프레임 픽
    topk_frames = list(obj.get("clip_topk_frames", []) or [])

    image_contents = []
    frame_used = None
    mask_pixel_ratio = None   # prompt 신호용

    # 우선순위: clip_topk_frames의 순서대로 + fallback은 mask_entries의 첫 항목
    ordered_candidates: List[Tuple[int, np.ndarray]] = []
    for f in topk_frames:
        if int(f) in mask_by_frame:
            ordered_candidates.append((int(f), mask_by_frame[int(f)]))
    if not ordered_candidates and mask_entries:
        # topk에 mask 없음 — 원본 순서 첫 것으로
        f0 = int(mask_entries[0][0])
        ordered_candidates.append((f0, np.asarray(mask_entries[0][1])))

    if not ordered_candidates:
        logger.warning(f"    obj={info['index']}: mask 후보 0개 — text만으로 질의")
    else:
        frame_idx, mask = ordered_candidates[0]
        img_path = keyframe_image_paths.get(frame_idx)

        if not (img_path and os.path.exists(img_path)):
            logger.warning(f"    obj={info['index']} frame={frame_idx}: 이미지 경로 없음 → {img_path}")
        else:
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                logger.warning(f"    obj={info['index']} frame={frame_idx}: cv2.imread 실패")
            else:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                target_mask = mask.astype(bool)
                if target_mask.shape[:2] != img_rgb.shape[:2]:
                    h, w = img_rgb.shape[:2]
                    target_mask = cv2.resize(
                        target_mask.astype(np.uint8), (w, h),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                # mask 커버리지 (프롬프트에 노출) — 매우 작은 fragment 판단 신호
                total_px = target_mask.shape[0] * target_mask.shape[1]
                mask_pixel_ratio = float(target_mask.sum()) / float(total_px) if total_px else 0.0

                highlighted = _draw_red_highlight(img_rgb, target_mask, alpha=0.3)

                if filtering_mask_dir:
                    os.makedirs(filtering_mask_dir, exist_ok=True)
                    save_path = os.path.join(
                        filtering_mask_dir,
                        f"obj_{info['index']}_frame_{frame_idx}_red.jpg",
                    )
                else:
                    save_path = f"/tmp/suspicious_obj_{info['index']}_frame_{frame_idx}_red.jpg"
                cv2.imwrite(save_path, cv2.cvtColor(highlighted, cv2.COLOR_RGB2BGR))

                image_contents.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{_encode_image_to_base64(save_path)}"},
                })
                frame_used = frame_idx

    context_block = f"\n\nAdditional structural context:\n{extra_context}" if extra_context else ""
    mask_cov_line = (
        f"- red region covers ~{mask_pixel_ratio*100:.2f}% of the image ({'TINY' if mask_pixel_ratio and mask_pixel_ratio < 0.005 else 'OK'})"
        if mask_pixel_ratio is not None else ""
    )

    text_prompt = f"""You are given ONE image of an indoor scene (gravity-aligned, Z-axis = height).
A target region is highlighted with a semi-transparent red fill and a thick red contour.
Your job is to decide whether that red region corresponds to a coherent standalone OBJECT,
or whether it is noise / background / a partial sliver of something else.

## Step 0 — SCALE INFERENCE (do this first)
Scene metadata says room_height = {ceiling_z - floor_z:.2f} m.
A typical indoor room (residential or office) is 2.4 ~ 3.0 m tall.
- If room_height falls in that range → confirms metric scale; treat ALL
  dimensions in this prompt as REAL METERS. Set scale_seems_metric=true.
- If far outside that range → flag scale_seems_metric=false.

Once metric scale is confirmed, use these typical sizes as your global reference:
- standing adult ≈ 1.7 m       - sofa: 0.8 m tall, 2.0 m wide
- doorway ≈ 2.0 m tall         - table: 0.7 m tall, 1.0-1.8 m wide
- carpet/rug ≈ 1.5 ~ 3.0 m     - book ≈ 0.15-0.25 m
- vase ≈ 0.15 ~ 0.30 m         - tray ≈ 0.20 ~ 0.40 m
- candle ≈ 0.10 ~ 0.30 m       - cup ≈ 0.08-0.12 m

## Step 1 — Classify the red region into one of:
  (1a) A coherent standalone furniture object (sofa, chair, table, cabinet, bed)
       → VALID
  (1b) A small portable item (book, cup, bottle, candle, vase, tray, tissue box,
       remote, plate, toy, lamp as whole, small decor) on a surface
       → VALID — size alone is NOT grounds for removal; evaluate shape and edges.
  (2)  Detection noise on a plain surface (wall, floor, ceiling tile)  → INVALID
  (3)  A fragment of a wall / floor / ceiling (flat uniform background)  → INVALID
  (4)  A partial face/side/sliver of a LARGER object (sofa arm, cabinet corner,
       lamp pole stripe — the FULL object is better captured by another detection)
       → INVALID
  (5)  Over-segmentation: a tiny chunk that belongs to a bigger neighbor → INVALID

## Step 2 — HARD RULES (apply strictly, do NOT be generous)

### Rule A — DISTRACTOR warning (image has many objects, only ONE is highlighted)
The image contains MANY objects. ALL objects OTHER than the red region are
DISTRACTORS — they exist nearby but are NOT what you evaluate.

Concrete traps to avoid:
- Red blob on floor with vase 30cm away    → red is FLOOR, NOT vase
- Red sliver next to sofa arm              → red is FRAGMENT, NOT sofa
- Red patch under a lamp                   → red is FLOOR, NOT lamp
- Small red shape near a flower pot        → judge red INTERIOR only

Cover the rest of the image mentally. The red boundary is the only truth.
NEVER let a nearby object's identity bleed into your label for the red region.

### Rule B — INTERIOR vs EXTERIOR contrast
Compare the red boundary's INTERIOR pixels with the IMMEDIATELY ADJACENT
exterior pixels (touching the boundary on all sides).
- DISTINCT (different color/texture) → real object inside the boundary.
- SAME (identical surface continues) → red just covers a piece of background.

Examples:
- Interior=reddish flat, Exterior=brown wood top → DISTINCT → tray on cabinet
- Interior=gray carpet, Exterior=gray carpet      → SAME → carpet fragment

### Rule C — ISOLATION test
Imagine I cropped ONLY the red boundary and showed you that crop. Could you
still identify a bounded object silhouette inside?
- YES → VALID, name the item ((1a) furniture or (1b) small portable).
- NO  → INVALID — fragment / noise / partial surface.

### Rule D — SIZE PRIOR + bbox_dims cross-check (TWO signals must agree)
Signal 1 (image-based): identify interior pattern → estimate typical size of
                        that object type from your world knowledge (in meters).
Signal 2 (geometry):    bbox_dims is the actual 3D extent in meters
                        (TRUST as ground-truth measurement).

Cross-check:
- typical_size ≈ bbox_dims (within ~2x) → consistent → VALID candidate
- typical_size ≫ bbox_dims               → bbox is just a corner/edge of a
                                            larger thing → PARTIAL → INVALID
- typical_size ≪ bbox_dims               → bbox is huge for that label →
                                            mismatched detection → INVALID

Examples:
- Interior=carpet fibers, bbox=0.3×0.4×0.01 → carpets ~2.5m → INCONSISTENT
                                              → PARTIAL → INVALID
- Interior=tray with rims, bbox=0.25×0.35×0.04 → trays 0.2-0.4m → consistent
                                                 → VALID
- Interior=sofa fabric+seam, bbox=0.5×0.6×0.3 → sofas ~1.8m → INCONSISTENT
                                                → PARTIAL → INVALID
- Interior=ceramic vase, bbox=0.18×0.18×0.30 → vases 0.15-0.30m → consistent
                                               → VALID

## Scene context (units: meters, Z=up, floor ≈ 0)
- Floor z   : {floor_z:.2f} m
- Ceiling z : {ceiling_z:.2f} m  (room height = {ceiling_z - floor_z:.2f} m)
  ← USE FOR SCALE INFERENCE (Step 0)

## Current hypothesis (verify with image; bbox_dims is GT measurement)
- clip_label          : {info['clip_label']}
- bbox_dims (dx,dy,dz): {info['bbox_dims']}  m   ← TRUE 3D measurement
- distance to floor   : {info['dist_to_floor']}  m
- distance to ceiling : {info['dist_to_ceiling']}  m
- n_points            : {info['n_points']}
- num_detections      : {info['num_detections']}
{mask_cov_line}{context_block}

## Output — JSON only, no other text
{{
  "scale_seems_metric": true or false,
  "scale_inference_note": "brief: room is X m, consistent/not with typical room",

  "red_region_describes": "literal description of pixels INSIDE the red boundary (texture, shape, edges). 1 sentence.",
  "surrounding_describes": "what touches the red boundary on the OUTSIDE (the surface red sits on). 1 sentence.",
  "interior_vs_exterior_distinct": true or false,

  "interior_pattern_implies_object_type": "tray|carpet|sofa|book|vase|fragment|...",
  "typical_real_size_estimate_m": "0.3" | "2.5" | "n/a",
  "bbox_dims_consistent_with_typical_size": true or false,
  "red_region_captures": "full" | "partial",

  "nearby_object_label": "vase|lamp|sofa|...|none",
  "likely_fragment_of": "wall|floor|ceiling|<nearby object>|none",
  "full_object_visible_in_red": true or false,

  "is_valid_object": true or false,
  "best_label": "single noun phrase, or null if invalid",
  "candidate_labels": ["alt1", "alt2", "alt3"],
  "confidence": 0.0-1.0,
  "reason": "grounded reason citing red interior, contrast with exterior, and size consistency"
}}"""

    messages_content = [{"type": "text", "text": text_prompt}] + image_contents

    logger.info(
        f"  Stage1.query obj={info['index']} id={str(obj.get('id',''))[:8]} "
        f"topk_frames={obj.get('clip_topk_frames',[])[:3]} "
        f"→ attached_images={len(image_contents)} frame_used={frame_used}"
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": messages_content}],
            max_tokens=800,
            temperature=0.1,
        )
        reply = response.choices[0].message.content.strip()
        if reply.startswith("```"):
            reply = reply.split("```")[1]
            if reply.startswith("json"):
                reply = reply[4:]
        parsed = json.loads(reply)

        is_valid = bool(parsed.get("is_valid_object", True))
        best_label = parsed.get("best_label")
        candidates = parsed.get("candidate_labels", []) or []
        confidence = float(parsed.get("confidence", 0.0) or 0.0)
        reason = parsed.get("reason", "")

        # 신규 12 필드
        scale_metric = bool(parsed.get("scale_seems_metric", True))
        scale_note = parsed.get("scale_inference_note", "")
        region_desc = parsed.get("red_region_describes", "")
        surrounding_desc = parsed.get("surrounding_describes", "")
        interior_distinct = bool(parsed.get("interior_vs_exterior_distinct", True))
        interior_type = str(parsed.get("interior_pattern_implies_object_type", "") or "").strip().lower()
        typical_size = str(parsed.get("typical_real_size_estimate_m", "") or "")
        bbox_consistent = bool(parsed.get("bbox_dims_consistent_with_typical_size", True))
        captures = str(parsed.get("red_region_captures", "full") or "full").strip().lower()
        nearby_label = str(parsed.get("nearby_object_label", "none") or "none").strip().lower()
        full_visible = bool(parsed.get("full_object_visible_in_red", True))
        fragment_of = str(parsed.get("likely_fragment_of", "none") or "none").strip().lower()

        # ── 6겹 자동 invalid ────────────────────────────────────────────
        BACKGROUND_FRAG = {
            "wall", "floor", "ceiling", "shower floor", "tile", "panel",
            "ceiling panel", "wall surface", "floor surface", "background",
        }
        best_label_lower = (best_label or "").strip().lower()

        override_reason = None
        # ① background fragment → 무조건 invalid
        if fragment_of in BACKGROUND_FRAG and is_valid:
            override_reason = f"background fragment ({fragment_of})"
            is_valid = False
        # ② interior == exterior (Rule B) — 같은 표면 위 마스크
        elif (not interior_distinct) and is_valid:
            override_reason = "interior identical to surrounding surface (no real object inside red)"
            is_valid = False
        # ③ visual-prior partial — typical size 보다 너무 작음
        elif captures == "partial" and is_valid:
            override_reason = (
                f"red_region_captures=partial of {interior_type} "
                f"(typical {typical_size}m)"
            )
            is_valid = False
        # ④ bbox_dims inconsistent — geometry 측 cross-check 실패
        elif (not bbox_consistent) and is_valid:
            override_reason = (
                f"bbox_dims inconsistent with typical size of {interior_type}"
            )
            is_valid = False
        # ⑤ nearby distractor hallucination
        elif (
            best_label_lower
            and nearby_label not in ("", "none", "null")
            and best_label_lower == nearby_label
            and not full_visible
            and is_valid
        ):
            override_reason = f"label={best_label} matches nearby distractor, not enclosed"
            is_valid = False
        # ⑥ fragment of nearby object + not fully visible
        elif (
            fragment_of not in ("", "none", "null")
            and fragment_of not in BACKGROUND_FRAG
            and not full_visible
            and is_valid
        ):
            override_reason = f"partial of nearby {fragment_of}, full not visible"
            is_valid = False

        # scale 단위 의심 시 — confidence 페널티만 (즉시 invalid 아님)
        if not scale_metric:
            confidence *= 0.5

        if override_reason:
            reason = (
                f"[override: {override_reason}] region={region_desc[:80]} | "
                f"surrounding={surrounding_desc[:60]} | original={reason[:80]}"
            )

        if not is_valid or not best_label:
            action = "remove"
            label = None
        else:
            cur = (info["clip_label"] or "").strip().lower()
            new = best_label.strip().lower()
            action = "keep" if cur and cur == new else "relabel"
            label = best_label.strip()

        return {
            "index": info["index"], "action": action, "label": label, "reason": reason,
            "candidate_labels": candidates, "confidence": confidence,
            "is_valid_object": is_valid, "frame_used": frame_used,
            "scale_seems_metric": scale_metric,
            "scale_inference_note": scale_note,
            "red_region_describes": region_desc,
            "surrounding_describes": surrounding_desc,
            "interior_vs_exterior_distinct": interior_distinct,
            "interior_pattern_implies_object_type": interior_type,
            "typical_real_size_estimate_m": typical_size,
            "bbox_dims_consistent_with_typical_size": bbox_consistent,
            "red_region_captures": captures,
            "nearby_object_label": nearby_label,
            "full_object_visible_in_red": full_visible,
            "likely_fragment_of": fragment_of,
        }
    except Exception as e:
        logger.warning(f"  Object {info['index']}: API error - {e}")
        return {
            "index": info["index"], "action": "keep", "label": info["clip_label"],
            "reason": f"API error: {e}", "candidate_labels": [], "confidence": 0.0,
            "is_valid_object": True, "frame_used": frame_used,
            "scale_seems_metric": True, "scale_inference_note": "",
            "red_region_describes": "", "surrounding_describes": "",
            "interior_vs_exterior_distinct": True,
            "interior_pattern_implies_object_type": "",
            "typical_real_size_estimate_m": "",
            "bbox_dims_consistent_with_typical_size": True,
            "red_region_captures": "full",
            "nearby_object_label": "none",
            "full_object_visible_in_red": True,
            "likely_fragment_of": "none",
        }


def filter_suspicious_objects(
    nodes: List[Dict],
    keyframe_image_paths: Dict[int, str],
    obj_to_masks: Optional[Dict] = None,
    mask_object_map: Optional[Dict] = None,   # deprecated: obj_to_masks 우선, 없을 때 여기서 invert
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
    world_points: Optional[np.ndarray] = None,
    floor_z: Optional[float] = None,
    ceiling_z: Optional[float] = None,
    filtering_mask_dir: Optional[str] = None,
) -> List[Dict]:
    """
    의심 객체를 ChatGPT로 필터링 (gravity-aligned, Z=up).
    대상: 라벨 없음, 노이즈, 바닥/천장 근처, 벽에 걸린 것 등
    키프레임 이미지 + mask 윤곽선 + 3D 정보 → keep/relabel/remove 판단.

    Parameters
    ----------
    obj_to_masks : {uuid_or_str: [(frame_idx, mask, conf), ...]}
                   v7_1의 invert_mask_object_map 결과를 그대로 전달.
    filtering_mask_dir : 하이라이트 이미지 저장 폴더 (save_dir/filtering_mask).
    """
    from openai import OpenAI
    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    # obj_to_masks_by_str 구축 (UUID/str 키 모두 str()로 정규화)
    obj_to_masks_by_str: Dict[str, List] = {}
    if obj_to_masks:
        for k, v in obj_to_masks.items():
            obj_to_masks_by_str[str(k)] = v
    elif mask_object_map:
        # fallback: mask_object_map을 역변환
        logger.info("obj_to_masks 미제공 → mask_object_map에서 역변환")
        for frame_idx, entries in mask_object_map.items():
            for entry in entries:
                m, obj_id, conf = entry[0], entry[1], entry[2] if len(entry) > 2 else 0.0
                key = str(obj_id)
                obj_to_masks_by_str.setdefault(key, []).append((frame_idx, m, conf))

    floor_z, ceiling_z = _resolve_floor_ceiling(nodes, floor_z, ceiling_z, world_points)
    suspicious = [obj for obj in nodes if _is_suspicious(obj, floor_z, ceiling_z)]

    if not suspicious:
        logger.info("No suspicious objects found.")
        return []

    logger.info(
        f"Found {len(suspicious)} suspicious objects. Querying GPT... "
        f"(obj_to_masks_by_str: {len(obj_to_masks_by_str)} entries, "
        f"filtering_mask_dir={filtering_mask_dir})"
    )

    results = []
    for obj in suspicious:
        r = _query_single_object_vision(
            obj, client, keyframe_image_paths, obj_to_masks_by_str,
            floor_z, ceiling_z, model,
            filtering_mask_dir=filtering_mask_dir,
        )
        results.append(r)
        logger.info(
            f"  Object {r['index']}: {r['action']} → {r['label']} "
            f"(conf={r['confidence']:.2f}, valid={r['is_valid_object']}) - {r['reason']}"
        )
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Helper: remove 일관 적용 (nodes + objects 동시 drop)
# ══════════════════════════════════════════════════════════════════════════════

def _apply_remove(
    nodes: List[Dict],
    objects: Optional[List[Dict]],
    remove_indices: Set[int],
) -> Tuple[List[Dict], Optional[List[Dict]]]:
    """nodes와 objects에서 remove_indices에 해당하는 항목을 동시에 drop."""
    if not remove_indices:
        return nodes, objects
    nodes = [n for n in nodes if n.get("index") not in remove_indices]
    if objects is not None:
        objects = [o for o in objects if o.get("index") not in remove_indices]
    return nodes, objects


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2: Static / Dynamic 분류
# ══════════════════════════════════════════════════════════════════════════════

def classify_static_dynamic(
    nodes: List[Dict],
    floor_supported_indices: Set[int],
    blocked_by_map: Dict[int, List[int]],
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
    world_points: Optional[np.ndarray] = None,
    floor_z: Optional[float] = None,
    ceiling_z: Optional[float] = None,
) -> List[Dict]:
    """
    구조적 필터 통과한 바닥 지지 후보만 GPT에 보내 static/dynamic 최종 판정.
    나머지 객체(위에 얹힌 것)는 자동으로 dynamic.

    Parameters
    ----------
    nodes : Stage 1 통과 노드 리스트
    floor_supported_indices : static_classifier.find_floor_supported의 1st 반환
    blocked_by_map          : 동 2nd 반환 (dynamic 객체의 이유 설명용)

    Returns: [{index, type, reason}, ...]
    """
    floor_z, ceiling_z = _resolve_floor_ceiling(nodes, floor_z, ceiling_z, world_points)

    # ── 1) Partition ───────────────────────────────────────────
    results: List[Dict] = []
    candidates: List[Dict] = []
    for obj in nodes:
        idx = int(obj["index"])
        if idx not in floor_supported_indices:
            blockers = blocked_by_map.get(idx, [])
            reason = (f"blocked by lower object(s) idx={blockers}"
                      if blockers else "no footprint / invalid")
            results.append({"index": idx, "type": "dynamic",
                            "tier_used": None, "reason": reason})
        else:
            candidates.append(obj)

    logger.info(
        f"Stage 2: {len(candidates)} floor-supported candidates → GPT, "
        f"{len(results)} auto-dynamic (blocked)"
    )
    if not candidates:
        return results

    # ── 2) Prepare + scene-relative percentile 주입 ───────────
    infos = [_prepare_object_info(o, floor_z, ceiling_z) for o in candidates]
    stats = _compute_scene_stats(candidates, infos)
    _inject_scene_ranks(infos, candidates, stats)

    # ── 3) Prompt ─────────────────────────────────────────────
    prompt = _build_classification_prompt(infos, stats, floor_z, ceiling_z)

    # ── 4) GPT 호출 ───────────────────────────────────────────
    from openai import OpenAI
    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=4000,
            temperature=0.1,
        )
        reply = response.choices[0].message.content.strip()
        if reply.startswith("```"):
            reply = reply.split("```")[1]
            if reply.startswith("json"):
                reply = reply[4:]
        gpt_results = json.loads(reply)

        # ── 5) Parse ──────────────────────────────────────────
        for r in gpt_results:
            results.append({
                "index": int(r["index"]),
                "type": r.get("type", "unknown"),
                "tier_used": r.get("tier_used"),
                "reason": r.get("reason", ""),
            })
        n_s = sum(1 for r in gpt_results if r.get("type") == "static")
        n_d = sum(1 for r in gpt_results if r.get("type") == "dynamic")
        n_c = sum(1 for r in gpt_results if r.get("tier_used") == "conflict")
        logger.info(
            f"Stage 2 GPT: {n_s} static, {n_d} dynamic, "
            f"{n_c} conflict-override (from {len(candidates)} candidates)"
        )
    except Exception as e:
        logger.error(f"Classification API error: {e}")
        for o in candidates:
            results.append({"index": int(o["index"]), "type": "unknown",
                            "tier_used": None, "reason": f"API error: {e}"})

    return results


# ══════════════════════════════════════════════════════════════════════════════
# 통합 파이프라인
# ══════════════════════════════════════════════════════════════════════════════

def _apply_filter_metadata(nodes: List[Dict], filter_results: List[Dict]) -> None:
    """filter_results의 action/reason/... 을 nodes in-place로 주입."""
    detail = {r["index"]: r for r in filter_results}
    for obj in nodes:
        fr = detail.get(obj["index"])
        if fr:
            obj["filter_action"] = fr["action"]
            obj["filter_reason"] = fr.get("reason", "")
            obj["filter_confidence"] = fr.get("confidence", 0.0)
            obj["filter_candidates"] = fr.get("candidate_labels", [])
        else:
            obj.setdefault("filter_action", "not_suspicious")
            obj.setdefault("filter_reason", None)
            obj.setdefault("filter_confidence", None)
            obj.setdefault("filter_candidates", None)


def run_classification_pipeline(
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
) -> Dict:
    """
    Phase 7 — Stage 1 필터 + 구조적 floor-supported 탐지 + Stage 2 분류.

    Step A: Stage 1 suspicious filtering (per-object vision GPT)
    Step B: remove 완전 drop (nodes + objects 동시)
    Step C: annotate_footprints (survivors만 alpha shape 계산)
    Step D: find_floor_supported
    Step G: Stage 2 static/dynamic (floor_supported 후보만 배치 GPT)

    Parameters
    ----------
    nodes_json_path : nodes.json 파일 경로
    image_paths     : 전체 이미지 경로 리스트 (vision 질의용)
    mask_object_map : {frame_idx: [(mask, obj_id, conf), ...]} (mask overlay용)
    objects         : global_objects (obj["pcd"] 포함). footprint 구축에 필수.

    Returns
    -------
    dict with surviving_indices / removed_indices / num_static / ...
    """
    from mapping import config as cfg
    from mapping.static_classifier import annotate_footprints, find_floor_supported

    with open(nodes_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    nodes = data["objects"]

    # floor/ceiling — scene_meta fallback
    if floor_z is None or ceiling_z is None:
        meta = (data.get("scene_meta") or {}).get("coord_align") or {}
        if floor_z is None:
            floor_z = meta.get("floor_z")
        if ceiling_z is None:
            ceiling_z = meta.get("ceiling_z")
        if floor_z is not None or ceiling_z is not None:
            logger.info(f"Loaded floor/ceiling from scene_meta: floor={floor_z}, ceiling={ceiling_z}")

    keyframe_paths = {i: p for i, p in enumerate(image_paths)} if image_paths else {}

    # ─────────────────────────────────────────────────────────────────────────
    # Step A: Stage 1 filtering (suspicious → vision)
    # ─────────────────────────────────────────────────────────────────────────
    import time as _time
    phase7_timings: Dict[str, float] = {}
    _t = _time.time()

    logger.info("=" * 50)
    logger.info("Step A: Stage 1 — suspicious filtering")
    logger.info("=" * 50)

    filtering_mask_dir = os.path.join(save_dir, "filtering_mask") if save_dir else None
    filter_results = filter_suspicious_objects(
        nodes=nodes, keyframe_image_paths=keyframe_paths,
        obj_to_masks=obj_to_masks, mask_object_map=mask_object_map,
        api_key=api_key,
        world_points=world_points, floor_z=floor_z, ceiling_z=ceiling_z,
        filtering_mask_dir=filtering_mask_dir,
    )

    # relabel 적용 + 메타데이터 주입 (remove drop은 Step B)
    relabel_map = {r["index"]: r["label"]
                   for r in filter_results if r["action"] == "relabel" and r.get("label")}
    for obj in nodes:
        if obj["index"] in relabel_map:
            obj["clip_label"] = relabel_map[obj["index"]]
    _apply_filter_metadata(nodes, filter_results)
    phase7_timings["A_stage1_vision"] = _time.time() - _t

    # ─────────────────────────────────────────────────────────────────────────
    # Step B: remove 완전 drop (nodes + objects 동시)
    # ─────────────────────────────────────────────────────────────────────────
    _t = _time.time()
    remove_indices = {r["index"] for r in filter_results if r["action"] == "remove"}
    nodes, objects = _apply_remove(nodes, objects, remove_indices)
    logger.info(f"Step B: {len(remove_indices)} removed → {len(nodes)} survivors")
    phase7_timings["B_remove"] = _time.time() - _t

    # ─────────────────────────────────────────────────────────────────────────
    # Step C: annotate_footprints (survivors만 alpha shape 계산)
    # ─────────────────────────────────────────────────────────────────────────
    _t = _time.time()
    floor_supported: Set[int] = set()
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

        # ── Step D: find_floor_supported ──
        _t = _time.time()
        floor_supported, blocked_by_map = find_floor_supported(
            nodes, overlap_thresh=cfg.FOOTPRINT_OVERLAP_THRESH,
        )
        phase7_timings["D_find_floor_supported"] = _time.time() - _t
    else:
        logger.warning("objects (with pcd) not provided — skipping structural filter.")
        floor_supported = {n["index"] for n in nodes}
        phase7_timings["C_annotate_footprints"] = 0.0
        phase7_timings["D_find_floor_supported"] = 0.0

    # ─────────────────────────────────────────────────────────────────────────
    # Step G: Stage 2 Static/Dynamic 분류
    # ─────────────────────────────────────────────────────────────────────────
    _t = _time.time()
    logger.info("=" * 50)
    logger.info("Step G: Stage 2 — static/dynamic classification")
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

    # ─────────────────────────────────────────────────────────────────────────
    # Step H: Rough spatial relations (static → [dynamic, ...])
    # footprint_poly가 아직 살아있을 때 실행. 이후 pop.
    # ─────────────────────────────────────────────────────────────────────────
    _t = _time.time()
    logger.info("=" * 50)
    logger.info("Step H: Rough spatial relations (static ↔ dynamic)")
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
    # edge의 in_bbox를 dynamic node에 부여할 수 있게 map
    in_bbox_map = {e["dynamic_idx"]: e.get("in_bbox", False) for e in rel_edges}
    for obj in nodes:
        idx = obj["index"]
        obj["rough_supports"]       = rough_children.get(idx, [])
        obj["rough_related_static"] = rough_related.get(idx)
        obj["rough_in_bbox"]        = in_bbox_map.get(idx, False)
        # polygon/bounds는 저장 X — area만 남김 (Step I/J/K는 obj_to_masks 기반이라 OK)
        obj.pop("footprint_poly", None)
        obj.pop("footprint_bounds", None)

    # ─────────────────────────────────────────────────────────────────────────
    # Step I/J/K: Semantic edge inference (MLLM)
    # ─────────────────────────────────────────────────────────────────────────
    _t = _time.time()
    semantic_result: Dict = {
        "edges": [], "none_filtered": [],
        "unmatched_resolved": [], "unmatched_no_relation": [],
    }
    try:
        if image_paths and (obj_to_masks or mask_object_map):
            logger.info("=" * 50)
            logger.info("Step I/J/K: Semantic edges (keyframe + MLLM)")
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
                background_labels=set(getattr(cfg, "SEM_BACKGROUND_LABELS",
                                              ("floor", "wall", "ceiling", "shower floor"))),
                save_responses=cfg.SEM_SAVE_GPT_RESPONSES,
            )
        else:
            logger.info("Step I/J/K skipped (no image_paths / masks)")
    except Exception as e:
        logger.warning(f"Step I/J/K failed (skipped): {e}", exc_info=True)
    phase7_timings["IJK_semantic_edges"] = _time.time() - _t

    # semantic edges를 node에 집약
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

    # 저장
    if output_path is None:
        output_path = nodes_json_path.replace(".json", "_classified.json")

    surviving_indices = sorted(int(n["index"]) for n in nodes)
    removed_indices = sorted(int(i) for i in remove_indices)

    # Phase 7 내부 Step별 타이밍 로그
    total_phase7 = sum(phase7_timings.values())
    logger.info("=" * 60)
    logger.info("Phase 7 per-step timings:")
    for k, v in phase7_timings.items():
        pct = (v / total_phase7 * 100) if total_phase7 > 0 else 0.0
        logger.info(f"  {k:<28}: {v:7.2f}s  ({pct:5.1f}%)")
    logger.info(f"  {'TOTAL_phase7':<28}: {total_phase7:7.2f}s")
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
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved → {output_path}")

    # Separate semantic_edges.json (편의 — 그래프 분석용)
    if save_dir and semantic_result.get("edges") is not None:
        try:
            sem_path = output_path.replace(
                "_nodes_classified.json", "_semantic_edges.json"
            )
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
            logger.info(f"Semantic edges saved → {sem_path}")
        except Exception as e:
            logger.warning(f"semantic_edges.json save failed: {e}")

    return output_data


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    parser = argparse.ArgumentParser(description="Classify objects as static/dynamic")
    parser.add_argument("--nodes_json", required=True, help="Path to nodes.json")
    parser.add_argument("--output", default=None, help="Output path (default: *_classified.json)")
    parser.add_argument("--api_key", default=None, help="OpenAI API key (default: env var)")
    args = parser.parse_args()

    run_classification_pipeline(
        nodes_json_path=args.nodes_json,
        output_path=args.output,
        api_key=args.api_key,
    )
