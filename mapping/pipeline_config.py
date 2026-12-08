"""
mapping/pipeline_config.py
===========================================================
config_v7_8_only_spatialoverlap.py 의 자립 복사본.
`run_instance_clip_mapping_v7_8_only_spatialoverlap_dbscan_merge_kf.py` 전용.

특징 (vs 부모 config):
  - LLMDet + SAM2 image predictor backend 사용 (YOLO/ultralytics SAM 미사용)
  - KeySG-style keyframe 모드 — chunk 안에서 IGGT raw feature 로 선택된
    keyframe 만 detection/누적 참여
  - DBSCAN: association-style merge 에서는 skip (run-script 상단 ASSOC_MERGE_DBSCAN)

다른 버전 영향 없음 — 이 파일은 _kf.py 만 import.

[원본 config_v7_8_only_spatialoverlap docstring 이하]
v7_8 (YOLO + Alpha-CLIP labeling) + alignment 없는 chunk 별 IGGT + **순수 spatial-only** cross-chunk merge.

`config_v7_8_spatialoverlap.py` 에서 semantic class_sim AND 조건을 제거한 롤백 버전.
다른 버전 (config.py, config_v7_8_spatialoverlap.py, config_v7_8_kv_caching.py 등) 에 영향 없음.

## v7_8_only_spatialoverlap 의 정체성
- IGGT alignment: ❌ 없음 (chunk 별 독립 inference)
- Within-chunk 매칭: IGGT feature OK (같은 batch 라 일관)
- Cross-chunk merge: **순수 spatial only** (visual ❌ + class_sim ❌)

## v7_8_spatialoverlap 와의 차이 (롤백 항목)
- ❌ 제거: V7_8_CROSS_EDGE_CLASS_SIM_THRESH (semantic 조건 자체 폐기)
- 🔁 복원: V7_8_CROSS_EDGE_SPATIAL_THRESH 0.40 → **0.60** (semantic 보완 없으니 다시 엄격)

## CHUNK_SIZE
- IGGT inference batch + matching loop 모두 V7_8_CHUNK_SIZE = 50 으로 통일
"""

import os

# ── Coordinate alignment ──────────────────────────────────────────────────────
ENABLE_GRAVITY_ALIGN = True
TARGET_UP_AXIS = "z"
FLOOR_TO_ZERO = True

# ── Static classifier (Phase 7 구조적 필터) ──────────────────────────────────
ALPHASHAPE_ALPHA = 1.0
FOOTPRINT_OVERLAP_THRESH = 0.20
FOOTPRINT_MIN_POINTS = 3
FOOTPRINT_JITTER_STD = 4e-3

# ── Rough spatial relation builder (static → [dynamic, ...]) ─────────────────
REL_OVERLAP_THRESH  = 0.3
REL_MAX_ABOVE       = 0.5
REL_Z_TOLERANCE     = 0.05
REL_CEILING_EXCLUDE = 0.3

# ── Semantic edge inference (Step I/J/K, MLLM) ───────────────────────────────
SEM_MAX_KEYFRAMES_PER_GROUP = 3
SEM_NEARBY_N_FOR_SOLO       = 8
SEM_UNMATCHED_CLOSEST_N     = 8
SEM_BACKGROUND_LABELS       = ("ceiling")
SEM_GPT_MODEL               = "gpt-4o"
SEM_SAVE_GPT_RESPONSES      = True
SEM_EDGE_COLOR_BY_RELATION  = True

# ── 경로 ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Dataset root. Override with the OSGU_DATA_ROOT environment variable.
DATA_ROOT = os.environ.get("OSGU_DATA_ROOT", os.path.join(BASE_DIR, "data"))
MODEL_PATH = os.path.join(BASE_DIR, "checkpoint", "iggt_checkpoint.pth")
YOLO_PATH  = os.path.join(BASE_DIR, "checkpoint", "yolov8l-world.pt")
SAM_PATH   = os.path.join(BASE_DIR, "checkpoint", "sam_l.pt")

TARGET_DIR = "./iggt_demo/demo10"
SAVE_DIR   = "./50nums_iggt_v7_8_only_spatialoverlap/room0"

# ── Dataset 선택 (replica | ai2thor) ─────────────────────────────────────────
DATASET_TYPE = "ai2thor"

#   - image_size: per-dataset IGGT/LLMDet/SAM2 input resolution. Picked to keep
#     the source aspect ratio (avoids horizontal/vertical stretch) while staying
#     divisible by 14 (DINOv2 patch size). Falls back to global IMAGE_SIZE if absent.
#   - multi_scene: when True, scene_id is overridden by the save_dir basename
#     (one config, many scenes). When False, the scene_id below is used as-is.
DATASETS = {
    "replica": {
        "root": DATA_ROOT,
        "scene_id": "room0",
        "cam_params": "cam_params.json",
        "stride": 10,
        "image_size": (504, 336),   # source 1200x680
        "multi_scene": True,        # room0/room1/office0/... selected via save_dir
        "save_root": "./50nums_iggt_v7_8_only_spatialoverlap_replica",
    },
    "ai2thor": {
        "root": DATA_ROOT,
        "scene_id": "FloorPlan",
        "cam_params": "cam_params_AI2THOR.json",
        "stride": 5,
        "image_size": (448, 336),   # source 640x480 (4:3) -> 14-multiple, aspect kept
        "multi_scene": False,       # single FloorPlan scene -> keep scene_id above
        "save_root": "./50nums_iggt_v7_8_only_spatialoverlap_ai2thor",
    },
    # Replica-Dataset (ScanNet-style sequence layout):
    #   <root>/<scene_id>/sequence/_info.txt
    #   <root>/<scene_id>/sequence/frame-XXXXXX.color.jpg
    #   <root>/<scene_id>/sequence/frame-XXXXXX.depth.pgm   (uint16, mm)
    #   <root>/<scene_id>/sequence/frame-XXXXXX.pose.txt    (4x4 c2w)
    # Intrinsics + depth scale are read from _info.txt (no external cam_params.json).
    "replica_v2": {
        "root": DATA_ROOT,
        "scene_id": "room_0",
        "stride": 10,
        "image_size": (504, 336),
        "multi_scene": True,        # room_0/room_1/... selected via save_dir
        "save_root": "./50nums_iggt_v7_8_only_spatialoverlap_replica_v2",
    },
}

# Legacy aliases
REPLICA_ROOT = DATASETS["replica"]["root"]
SCENE_ID     = "room0"
STRIDE       = DATASETS["replica"]["stride"]

# ── Chunk 처리 (v7) ──────────────────────────────────────────────────────────
CHUNK_SIZE = 200
CHUNK_OVERLAP = 0
CROSS_CHUNK_CLIP_THRESH = 0.00
CROSS_CHUNK_OVERLAP_THRESH = 0.70
CLASS_SIM_THRESH = 0.80

# ── IGGT ──────────────────────────────────────────────────────────────────────
IMAGE_SIZE = (504, 336)
FEAT_DIM   = 8

# ── Detection (YOLO-World + SAM) ──────────────────────────────────────────────
# Phase A patch: KeySG default 와 같은 0.4 로 ↑ (작은/희미한 객체 false positive ↓).
YOLO_CONF = 0.4

CLASSES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replica_gt_label.txt")
with open(CLASSES_FILE, "r") as f:
    CLASSES = [line.strip() for line in f if line.strip()]

# Phase A patch: 배경 라벨 drop 제거 — KeySG 처럼 wall/floor/ceiling 도 객체화.
SKIP_BG_CLASSES = ["wall", "floor", "ceiling"]

# ── Mask 필터링 ───────────────────────────────────────────────────────────────
# Phase A patch: mask conf 2 차 컷 제거 (0.25 → 0.0). YOLO_CONF=0.4 가 1차 컷 역할.
MASK_CONF_THRESHOLD  = 0.0
SAM_PRED_IOU_THRESH  = 0.88
MASK_AREA_THRESHOLD  = 25
# Phase A patch: area ratio cut 사실상 비활성 (1.0). Phase B 의 corner-rule 이 대체.
MAX_BBOX_AREA_RATIO  = 1.0
MIN_POINTS_THRESHOLD = 16

# ── Feature Pooling ───────────────────────────────────────────────────────────
POOL_METHOD = "weighted_mean"

# ── Point Cloud 처리 ──────────────────────────────────────────────────────────
DOWNSAMPLE_VOXEL_SIZE = 0.010
OBJ_PCD_MAX_POINTS    = 5000
DBSCAN_REMOVE_NOISE   = True
DBSCAN_MIN_POINTS     = 10
DBSCAN_EPS            = 0.1

# ── Matching (AND 조건) ───────────────────────────────────────────────────────
SPATIAL_THRESH = 0.20
VISUAL_THRESH  = 0.80

# ─────────────────────────────────────────────────────────────────────────────
# v7_8 chunk-based matching/merging thresholds
# ★ CHUNK_SIZE = 50 — IGGT inference batch 와 matching loop chunk 둘 다 같은 값
# ─────────────────────────────────────────────────────────────────────────────
V7_8_CHUNK_SIZE = 50

# Mask/detection -> chunk-local 3D object matching (within chunk)
V7_8_MASK3D_MATCH_VISUAL_THRESH  = 0.80   # IGGT feature cosine — chunk 내부 일관 IGGT 라 사용
V7_8_MASK3D_MATCH_SPATIAL_THRESH = 0.20
V7_8_MASK3D_MATCH_OVERLAP_DIST   = 0.010

# Chunk-local duplicate merge (within chunk)
V7_8_LOCAL_DUP_VISUAL_THRESH    = 0.80   # IGGT feature cosine — chunk 내부 일관 IGGT 라 사용
V7_8_LOCAL_DUP_OVERLAP_THRESH   = 0.60
V7_8_LOCAL_DUP_OVERLAP_DIST     = 0.010
V7_8_LOCAL_DUP_BBOX_GAP_MARGIN  = 0.05

# ─────────────────────────────────────────────────────────────────────────────
# KeySG-style within-chunk matching (_kf.py 전용)
#   ① IoU/IoMin prefilter  ② FAISS NN-radius overlap (max of two sides)
#   ③ IGGT visual_sim (chunk 내부 reference 일관) — 셋 다 AND
# 다른 버전에서는 import 안 함, 자기네 V7_8_MASK3D_MATCH_* 사용.
# ─────────────────────────────────────────────────────────────────────────────
V7_8_KEYSG_IOU_PREFILTER  = 0.05     # KeySG default. max(IoU, IoMin) prefilter
V7_8_KEYSG_OVERLAP_RADIUS = 0.010    # SGGT 기존 (KeySG default 0.020 보다 엄격)
# ★ radius 가 KeySG default 0.020 → 0.010 으로 줄어든 만큼 ratio 도 자연 감소.
#   r=0.010 에서 SGGT 기존 V7_8_MASK3D_MATCH_SPATIAL_THRESH = 0.20 와 동일하게 맞춤.
V7_8_KEYSG_SIM_THRESH     = 0.40     # was 0.50 (KeySG default at r=0.020)
V7_8_KEYSG_VISUAL_THRESH  = 0.80     # IGGT cosine threshold

# Chunk-local dedup (merge_duplicate_objects) — 조금 더 strict
V7_8_KEYSG_DUP_IOU_PREFILTER  = 0.05
V7_8_KEYSG_DUP_OVERLAP_RADIUS = 0.010
# r=0.010 에서 SGGT 기존 V7_8_LOCAL_DUP_OVERLAP_THRESH = 0.60 와 동일하게 맞춤.
V7_8_KEYSG_DUP_SIM_THRESH     = 0.80   # was 0.65 (KeySG post_hoc default at r=0.020)
V7_8_KEYSG_DUP_VISUAL_THRESH  = 0.80

# ─────────────────────────────────────────────────────────────────────────────
# Per-frame tagging mode (LLMDet text prompt 의 소스 선택)
#   "static" : 정적 CLASSES (ScanNet200) 사용 — VLM/RAM++ 둘 다 비활성
#   "ram"    : RAM++ 로컬 모델 (KeySG-style dynamic prompt)
#   "vlm"    : OpenAI VLM (gpt-5-mini 등) keyframe 마다 1콜 → JSON 태그 리스트
#              KeySG models/llm/gpt_vlm.py:tag_objects_in_image 와 같은 동작.
# 트리거: TAGGING_MODE 한 줄만 바꾸면 init/detect 양쪽 모두 분기 됨.
# ─────────────────────────────────────────────────────────────────────────────
TAGGING_MODE      = "vlm"           # "static" | "ram" | "vlm"

# RAM++ (TAGGING_MODE == "ram" 일 때만 로드)
RAM_PLUS_CKPT     = os.path.join(BASE_DIR, "checkpoint", "ram_plus_swin_large_14m.pth")
RAM_IMAGE_SIZE    = 384
RAM_MAX_TAGS      = 80              # KeySG tag_rooms default (scene_descriptor.py:60)

# VLM (TAGGING_MODE == "vlm" 일 때만 활성). OPENAI_API_KEY 필요.
VLM_PROVIDER      = "openai"
VLM_MODEL         = "gpt-5-mini"
VLM_MAX_TAGS      = 80              # KeySG tag_rooms default (scene_descriptor.py:60)

# Background 제외 옵션 (TAGGING_MODE == "vlm" 일 때만 의미 있음).
#   False → 원본 동작: VLM 이 wall/floor/ceiling 도 태깅.
#   True  → VLM 태깅 프롬프트에서 wall/floor/ceiling 제외 (window/door 는 유지).
#           추가로 LLMDet 의 skip_bg_classes 문자열 필터도 함께 작동.
VLM_EXCLUDE_BACKGROUND = True
VLM_BACKGROUND_LABELS  = ("wall", "floor", "ceiling")

# Backward-compat: 기존 코드가 cfg.USE_RAM_TAGGING 만 보던 경로용 별칭.
# 새 분기 로직은 TAGGING_MODE 를 직접 본다.
USE_RAM_TAGGING   = (TAGGING_MODE == "ram")
USE_VLM_TAGGING   = (TAGGING_MODE == "vlm")

# ─────────────────────────────────────────────────────────────────────────────
# Cross-chunk local object graph edge — ★ 순수 spatial only 정체성
# IGGT feature 가 chunk 마다 다른 reference 라 visual sim 비활성.
# semantic class sim 도 사용하지 않음 (롤백). spatial overlap 0.6 단독 조건.
# ─────────────────────────────────────────────────────────────────────────────
V7_8_CROSS_EDGE_VISUAL_THRESH    = -1.0    # visual sim 비활성 (모든 cosine 통과)
V7_8_CROSS_EDGE_SPATIAL_THRESH   = 0.60    # 순수 spatial only — semantic 보완 없으니 엄격
V7_8_CROSS_EDGE_OVERLAP_DIST     = 0.010
V7_8_CROSS_EDGE_BBOX_GAP_MARGIN  = 0.05

# Final global overlap + class merge — v7_8 동일 (IGGT visual 안 씀)
V7_8_FINAL_MERGE_OVERLAP_THRESH    = 0.40
V7_8_FINAL_MERGE_OVERLAP_DIST      = 0.010
V7_8_FINAL_MERGE_BBOX_GAP_MARGIN   = 0.05
V7_8_FINAL_MERGE_CLASS_SIM_THRESH  = 0.80

# ── v7_8 Phase 10 (suspicious filter) ─────────────────────────────────────────
V7_8_PHASE10_NPOINTS_THRESH = 100
V7_8_PHASE10_NOBS_THRESH    = 2

V7_8_USE_ROBUST_Z       = False
V7_8_Z_PERCENTILE_LOW   = 2.0
V7_8_Z_PERCENTILE_HIGH  = 98.0

V7_8_PHASE10_SURFACE_FILTER_ENABLED = False
V7_8_PHASE10_CEILING_NEAR_M       = 0.20
V7_8_PHASE10_CEILING_MAX_DZ_M     = 0.30
V7_8_PHASE10_FLOOR_NEAR_M         = 0.05
V7_8_PHASE10_FLOOR_THIN_DZ_M      = 0.05
V7_8_PHASE10_WALL_THIN_M          = 0.10
V7_8_PHASE10_WALL_MIN_DZ_M        = 0.30
V7_8_PHASE10_WALL_MIN_ELEVATION_M = 0.50

V7_8_PHASE10_SOLO_RADIUS_MIN    = 0.25
V7_8_PHASE10_SOLO_RADIUS_MAX    = 1.2
V7_8_PHASE10_SOLO_RADIUS_SCALE  = 1.0
V7_8_PHASE10_SOLO_MAX_NEIGHBORS = 4
V7_8_PHASE10_SOLO_MAX_KEYFRAMES = 50

V7_8_PHASE10_VALIDITY_FILL_ALPHA      = 0.25
V7_8_PHASE10_VALIDITY_SMALL_ALPHA     = 0.30
V7_8_PHASE10_VALIDITY_SMALL_AREA_PX   = 400
V7_8_PHASE10_VALIDITY_ADAPTIVE_THICK  = True
V7_8_PHASE10_VALIDITY_MAX_THICK       = 3
V7_8_PHASE10_VALIDITY_TINY_AREA_PX    = 200
V7_8_PHASE10_VALIDITY_CONTOUR_THICK   = 2
V7_8_PHASE10_VALIDITY_DUAL_IMAGE      = True

V7_8_PHASE10_EDGE_FILL_ALPHA          = 0.25
V7_8_PHASE10_EDGE_ADAPTIVE_THICK      = True
V7_8_PHASE10_EDGE_MAX_THICK           = 2
V7_8_PHASE10_EDGE_TINY_AREA_PX        = 200
V7_8_PHASE10_EDGE_CONTOUR_THICK       = 2
V7_8_PHASE10_EDGE_DUAL_IMAGE          = True

V7_8_PHASE10_EDGE_OPEN_VOCAB     = True
V7_8_PHASE10_EDGE_CONF_THRESH    = 0.5
V7_8_PHASE10_DEDUP_SEMANTIC_GPT  = True
V7_8_PHASE10_DEDUP_ONE_PER_PAIR  = True

# ── Post-processing ───────────────────────────────────────────────────────────
DENOISE_INTERVAL    = 20
FILTER_INTERVAL     = -1
MERGE_INTERVAL      = -1
OBJ_MIN_POINTS      = 0
OBJ_MIN_DETECTIONS  = 1

# ── Duplicate Merge ───────────────────────────────────────────────────────────
MERGE_OVERLAP_THRESH    = 0.70
MERGE_VISUAL_SIM_THRESH = 0.80
BBOX_GAP_MERGE_MARGIN   = 0.05

# ── CLIP Top-K 선정 (Alpha-CLIP labeling Phase 8) ─────────────────────────────
CLIP_TOPK            = 5
CLIP_COVERAGE_WEIGHT = 1.0
CLIP_VIS_THRESHOLD   = 0.2
CLIP_MIN_BBOX_SIZE   = 10
CLIP_BLUR_SIGMA      = 20
OVERLAP_DIST_THRESH  = 0.010
