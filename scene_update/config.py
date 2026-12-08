"""SUConfig — Scene Update 전용 설정.

Base 값들은 ``mapping.pipeline_config`` 의 값을
**참조만** 한다 (mutate 금지). scene-update 만의 임계값/스위치는 본 dataclass
필드로 둔다.

다른 v7_8 변형 스크립트엔 영향이 0 인 독립 모듈.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

from mapping import pipeline_config as _base_cfg


# ─────────────────────────────────────────────────────────────────────────────
# Helpers for default field values (mutable defaults forbidden by dataclass)
# ─────────────────────────────────────────────────────────────────────────────
def _active_dataset_spec() -> dict:
    """현재 활성 dataset spec (DATASETS[DATASET_TYPE])."""
    ds_type = getattr(_base_cfg, "DATASET_TYPE", None)
    datasets = getattr(_base_cfg, "DATASETS", {}) or {}
    return (datasets.get(ds_type, {}) if ds_type else {}) or {}


def _default_image_size() -> Tuple[int, int]:
    """active dataset spec 의 image_size 우선. AI2THOR=(448, 336), Replica=(504, 336)."""
    spec = _active_dataset_spec()
    if spec and "image_size" in spec:
        return tuple(spec["image_size"])
    return tuple(_base_cfg.IMAGE_SIZE)


def _default_cam_params_path() -> str:
    """active dataset spec 의 cam_params 파일 절대경로 (AI2THOR=cam_params_AI2THOR.json)."""
    spec = _active_dataset_spec()
    root = spec.get("root", "")
    cam_name = spec.get("cam_params", "cam_params.json")
    if root and cam_name:
        cand = os.path.join(root, cam_name)
        if os.path.isfile(cand):
            return cand
    return ""


def _default_dataset_root() -> str:
    spec = _active_dataset_spec()
    return str(spec.get("root", "") or "")


def _default_dataset_scene_id() -> str:
    spec = _active_dataset_spec()
    return str(spec.get("scene_id", "") or "")


def _default_stride() -> int:
    """base cfg 의 active dataset stride 그대로 (AI2THOR=5, Replica=10 등)."""
    ds_type = getattr(_base_cfg, "DATASET_TYPE", "ai2thor")
    datasets = getattr(_base_cfg, "DATASETS", {}) or {}
    spec = datasets.get(ds_type, {}) or {}
    return int(spec.get("stride", getattr(_base_cfg, "STRIDE", 1)) or 1)


def _default_bg_class_names() -> Tuple[str, ...]:
    base = tuple(getattr(_base_cfg, "SKIP_BG_CLASSES", ()) or ())
    extra = ("wall", "ceiling", "floor", "window", "door")
    seen = set()
    out = []
    for c in tuple(base) + extra:
        c_lower = str(c).strip().lower()
        if c_lower and c_lower not in seen:
            seen.add(c_lower)
            out.append(c_lower)
    return tuple(out)


# ─────────────────────────────────────────────────────────────────────────────
# SUConfig
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class SUConfig:
    """Scene Update 실행 설정.

    Base 값 (``_base_cfg`` 에서 가져오는 것) 은 default 로 들어가지만 SUConfig
    인스턴스를 수정해도 base cfg 자체엔 영향 없음.
    """

    # ─── Paths (CLI 로 받음) ───
    before_scene_dir: str = ""
    new_target_dir:   str = ""
    save_dir:         str = ""
    scene_name:       str = ""
    # cam_params_path 미지정 시 active dataset spec (AI2THOR=cam_params_AI2THOR.json) 자동
    cam_params_path:  str = field(default_factory=_default_cam_params_path)

    # ─── Base 에서 가져오는 값 (이미지/IGGT/DBSCAN/임계값) ───
    image_size:           Tuple[int, int] = field(default_factory=_default_image_size)
    iggt_chunk_size:      int = int(getattr(_base_cfg, "IGGT_CHUNK_SIZE", 50))
    iggt_chunk_overlap:   int = int(getattr(_base_cfg, "CHUNK_OVERLAP", 0))
    feat_dim:             int = int(getattr(_base_cfg, "FEAT_DIM", 8))

    downsample_voxel:     float = float(getattr(_base_cfg, "DOWNSAMPLE_VOXEL_SIZE", 0.010))
    obj_pcd_max_points:   int   = int(getattr(_base_cfg, "OBJ_PCD_MAX_POINTS", 5000))
    dbscan_remove_noise:  bool  = bool(getattr(_base_cfg, "DBSCAN_REMOVE_NOISE", True))
    dbscan_eps:           float = float(getattr(_base_cfg, "DBSCAN_EPS", 0.1))
    dbscan_min_points:    int   = int(getattr(_base_cfg, "DBSCAN_MIN_POINTS", 10))

    mask_conf_threshold:  float = float(getattr(_base_cfg, "MASK_CONF_THRESHOLD", 0.25))
    sam_pred_iou_thresh:  float = float(getattr(_base_cfg, "SAM_PRED_IOU_THRESH", 0.88))
    mask_area_threshold:  int   = int(getattr(_base_cfg, "MASK_AREA_THRESHOLD", 25))
    max_bbox_area_ratio:  float = float(getattr(_base_cfg, "MAX_BBOX_AREA_RATIO", 0.5))
    min_points_threshold: int   = int(getattr(_base_cfg, "MIN_POINTS_THRESHOLD", 16))

    overlap_dist_thresh:  float = float(getattr(_base_cfg, "OVERLAP_DIST_THRESH", 0.010))

    # within-chunk local dup (SGGT v7_8)
    local_dup_visual_thresh:   float = float(getattr(_base_cfg, "V7_8_LOCAL_DUP_VISUAL_THRESH",  0.80))
    # ① 청크 내: 개별 mask detection 들이 순차 누적되며 local 3D object 로 병합.
    #    cross-frame 점군은 1cm 안에서 적게 겹치므로 thresh 를 낮게(0.1) — 같은
    #    객체의 mask 들이 잘 뭉치게. (② cross-chunk 와 별개 관리)
    local_dup_overlap_thresh:  float = 0.1
    local_dup_overlap_dist:    float = float(getattr(_base_cfg, "V7_8_LOCAL_DUP_OVERLAP_DIST",   0.010))
    # [DEPRECATED] 청크-내 결합에서 bbox_gap 게이트는 제거됨 — 대신 AABB 교차(binary)
    # 로 컷오프 (created_chunk_merge._bbox_overlap). 이 필드는 cross_chunk_merge 등
    # 다른 곳에서 아직 쓸 수 있어 남겨두지만 청크-내엔 영향 없음.
    local_dup_bbox_gap_margin: float = 10.0

    # cross-chunk merge (spatial only)
    cross_chunk_overlap_thresh:  float = float(getattr(_base_cfg, "V7_8_CROSS_EDGE_SPATIAL_THRESH", 0.70))
    cross_chunk_overlap_dist:    float = float(getattr(_base_cfg, "V7_8_CROSS_EDGE_OVERLAP_DIST",   0.010))
    cross_chunk_bbox_gap_margin: float = float(getattr(_base_cfg, "V7_8_CROSS_EDGE_BBOX_GAP_MARGIN", 0.05))

    # final semantic-overlap merge
    final_merge_overlap_thresh:    float = float(getattr(_base_cfg, "V7_8_FINAL_MERGE_OVERLAP_THRESH", 0.70))
    final_merge_overlap_dist:      float = float(getattr(_base_cfg, "V7_8_FINAL_MERGE_OVERLAP_DIST",   0.010))
    final_merge_bbox_gap_margin:   float = float(getattr(_base_cfg, "V7_8_FINAL_MERGE_BBOX_GAP_MARGIN", 0.05))
    final_merge_class_sim_thresh:  float = float(getattr(_base_cfg, "V7_8_FINAL_MERGE_CLASS_SIM_THRESH", 0.80))

    # coord align (base 의 ENABLE_GRAVITY_ALIGN/FLOOR_TO_ZERO/TARGET_UP_AXIS — 새 run 은
    # initial scene_meta 의 coord_align 을 적용하므로 새 gravity_align 은 default off.
    # 다만 fallback 으로 base 값을 keep.)
    enable_gravity_align: bool = bool(getattr(_base_cfg, "ENABLE_GRAVITY_ALIGN", False))
    floor_to_zero:        bool = bool(getattr(_base_cfg, "FLOOR_TO_ZERO", False))
    target_up_axis:       str  = str(getattr(_base_cfg, "TARGET_UP_AXIS", "z"))

    # ─── Scene-update 전용 노브 ───
    # IGGT 매칭 게이팅
    iggt_topk:               int   = 5
    tau_iggt_sim:            float = 0.30
    tau_new_gaussian_dist:   float = 0.25     # m
    tau_match_gaussian_dist: float = 0.25     # m

    # [DEPRECATED] 이전엔 tau_bbox_iou / tau_bbox_obj_coverage 임계 게이트를 썼으나
    # 지금은 어느 정도라도 겹치면 통과 (binary intersect, compute 절감 컷오프만).
    # 진짜 판정은 IGGT sim·K-Gauss 거리. 두 필드 코드에선 안 읽음.
    tau_bbox_iou:            float = 0.02
    tau_bbox_obj_coverage:   float = 0.50
    # detection 3D bbox 만들 때 mask 안 valid points 최소 개수
    min_det_bbox_points:     int   = 16

    # ── d_mask coverage 거리 경로 (OFF) ──
    # detection bbox 가 객체를 tau_bbox_obj_coverage 이상 덮으면, mask-중심 거리
    # (d_center) 대신 "객체 K-Gauss 에 가장 가까운 detection 점" 거리(d_mask)를
    # 써서 d = min(d_center, d_mask). SAM mask 가 커서 중심점이 엉뚱한 곳에
    # 찍히는 경우를 구제하려는 것이지만 — 작은 객체가 큰 detection 에 덮여
    # 흡수되거나(pillow→bowl), 0.59m 떨어진 객체를 0.25 게이트 너머로 잘못
    # 매칭시키는(cardboard box→옛 pillow) 부작용이 있어 끈다.
    # ★ 나중에 다시 켜려면 이 값을 True 로 바꾸면 됨.
    use_coverage_dist_path:  bool  = False

    # ── containment 게이트 (비활성) ──
    # "작은 객체가 큰 객체에 흡수되는 것 차단" 용으로 넣었으나, 흡수돼야 하는
    # 케이스(sofa 안 cushion)와 흡수되면 안 되는 케이스(table 안 box)가 기하학적으로
    # 동일해 둘을 구분 못 한다. box→table 오매칭은 IGGT pooling 정제 + winner=sim
    # 으로 이미 해결됐으므로 게이트는 끈다. (코드는 플래그로 남겨둠)
    use_containment_gate:    bool  = False
    tau_gauss_coverage:      float = 0.25
    containment_radius:      float = 0.12    # m — μ 가 "덮였다" 고 볼 detection 점 거리
    # detection 점이 이보다 적으면 coverage 신뢰 불가 → 게이트 미적용
    min_det_pts_for_containment: int = 32

    # score fusion (final_change_detection.py 식)
    use_score_fusion_for_match: bool  = True
    use_sim_norm_in_score:      bool  = False
    w_dist_match:               float = 1.0
    w_sim_match:                float = 2.0
    tau_score_match:            float = 0.8
    # One new mask should revive at most one before object. Multiple new masks
    # may still match the same before object across keyframes.
    max_alive_per_det:          int   = 1

    # detection conf gates
    # conf = LLMDet open-vocab detector 의 박스 점수. 작은 객체(statue 등)는
    # conf 가 0.4~0.6 라 0.6 게이트면 created 진입이 막힌다 → 0.45 로 완화.
    use_det_conf_gate_for_created: bool  = True
    tau_conf_created:              float = 0.45
    use_det_conf_gate_for_match:   bool  = False
    tau_conf_match:                float = 0.0

    # background skip
    skip_bg_in_cd:  bool                  = True
    bg_class_names: Tuple[str, ...]       = field(default_factory=_default_bg_class_names)

    # consec-frame confirm
    min_consecutive_frames: int = 5
    min_total_detections:   int = 10
    # 청크 내 누적 최소 횟수 — 1 이면 끔. 3 이면 한 청크 안에서 3번 이상
    # 누적된 chunk_local 객체만 cross_chunk 로 promote (자잘한 1~2회 노이즈 컷).
    min_chunk_local_detections: int = 3
    # keyframe-only update 에서는 한두 selected keyframe 에서 detector 가 빠질 수 있음.
    # obs order gap <= 이 값이면 같은 연속 관측 run 으로 본다.
    consecutive_obs_gap:    int = 2

    # ── ★ Soft class text-similarity gate (CLIP text embedding 기반) ──
    # True 면 매칭/병합 시 두 라벨의 CLIP text cosine sim 이 tau_class_text 이상
    # 일 때만 같은 종류로 인정 → box↔table 흡수 같은 명백히 다른 종류 차단.
    # synonym (doorknob↔door handle, statue↔sculpture) 은 sim 0.9+ 로 통과.
    # 부분-전체 (cushion↔sofa) 는 sim 낮아도 화이트리스트로 통과 처리.
    # False 면 게이팅 끔(현재 동작 유지).
    use_class_text_gate:    bool  = False
    tau_class_text:         float = 0.75

    # mask center → 3D projection
    depth_scale:        float = 1.0
    center_depth_ksize: int   = 5
    min_depth:          float = 1e-6
    eps:                float = 1e-6

    # K-Gaussian for appeared (mapping/object_repr.py 재사용)
    obj_repr_mode:   str = "gmm"

    # 시각화 (GLB)
    viz_glb_enabled:           bool = True
    viz_debug_overlay:         bool = True   # K-Gauss + new pcd overlay GLB 자동 산출
    viz_glb_with_alive_context: bool = False
    viz_apply_glb_init_transform: bool = True
    viz_color_disappeared:     Tuple[int, int, int] = (220, 30, 30)
    viz_color_appeared:        Tuple[int, int, int] = (30, 200, 50)
    viz_color_alive_context:   Tuple[int, int, int] = (140, 140, 140)
    viz_alive_alpha:           float = 0.35

    # 디버그 산출
    save_per_chunk_debug:  bool = True
    save_per_frame_debug:  bool = True
    log_level:             str  = "INFO"

    # 정합 정책: initial scene_meta 의 coord_align (R_align/first_pose_inv/floor_offset)
    # 을 새 시퀀스 pose 에 적용해 같은 world frame 으로 가져온다.
    apply_initial_coord_align: bool = True

    # 새 시퀀스 stride — base cfg 의 active dataset stride 그대로 (AI2THOR=5).
    stride: int = field(default_factory=_default_stride)

    # ─── 후속 (이번 버전 미사용) ───
    pair_moved_objects: bool = False
    write_updated_unified_scene: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def resolve_scene_name(before_scene_dir: str, fallback: str = "scene") -> str:
    """``before_scene_dir`` basename 을 scene_name 으로 사용 (없으면 fallback)."""
    name = os.path.basename(os.path.normpath(before_scene_dir))
    return name if name else fallback


def resolve_save_dir(su_cfg: "SUConfig") -> str:
    """save_dir 이 비어있으면 before_scene_dir 옆에 ``scene_update_results/`` 로 둠."""
    if su_cfg.save_dir:
        return su_cfg.save_dir
    parent = os.path.dirname(os.path.normpath(su_cfg.before_scene_dir))
    return os.path.join(parent, "scene_update_results", su_cfg.scene_name or "scene")
