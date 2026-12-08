"""
mapping/config.py
=================
IGGT Concept-Graph Mapping 파이프라인 설정.
실험 시 이 파일만 수정하면 됨.
"""

import os

# ── Coordinate alignment ──────────────────────────────────────────────────────
ENABLE_GRAVITY_ALIGN = True   # True면 로더 직후 Z=up으로 회전
TARGET_UP_AXIS = "z"          # "x" | "y" | "z"
FLOOR_TO_ZERO = True          # True면 정렬 후 추가 시프트로 floor ≈ 0

# ── Static classifier (Phase 7 구조적 필터) ──────────────────────────────────
ALPHASHAPE_ALPHA = 1.0            # 0이면 convex, 클수록 concave
FOOTPRINT_OVERLAP_THRESH = 0.20   # (A∩B).area / A.area >= 이면 blocked
FOOTPRINT_MIN_POINTS = 3
FOOTPRINT_JITTER_STD = 4e-3

# ── Rough spatial relation builder (static → [dynamic, ...]) ─────────────────
REL_OVERLAP_THRESH  = 0.3    # d footprint의 30% 이상이 s footprint와 겹쳐야
REL_MAX_ABOVE       = 0.5    # d_bot이 s_top 보다 최대 0.5m 위까지 허용 (stack 수용)
REL_Z_TOLERANCE     = 0.05   # d_bot < s_bot - 이 값 이면 d가 s 아래  
REL_CEILING_EXCLUDE = 0.3    # d_top이 ceiling_z - 0.3 이상이면 천장 마운트 → 배제

# ── Semantic edge inference (Step I/J/K, MLLM) ───────────────────────────────
SEM_MAX_KEYFRAMES_PER_GROUP = 3       # Step I: static 그룹당 최대 keyframe 수
SEM_NEARBY_N_FOR_SOLO       = 8       # Step I solo/unmatched: keyframe에 포함시킬 주변 visible 객체 수 (색 팔레트 = 8)
SEM_UNMATCHED_CLOSEST_N     = 8       # Step K: unmatched context 후보 개수
SEM_BACKGROUND_LABELS       = ("floor", "wall", "ceiling", "shower floor")
SEM_GPT_MODEL               = "gpt-4o"
SEM_SAVE_GPT_RESPONSES      = True    # semantic_edges/response_*.txt 저장 여부
SEM_EDGE_COLOR_BY_RELATION  = True    # GLB 엣지 relation별 색상 on/off

# ── 경로 ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Dataset root. Override with the OSGU_DATA_ROOT environment variable.
DATA_ROOT = os.environ.get("OSGU_DATA_ROOT", os.path.join(BASE_DIR, "data"))

MODEL_PATH = os.path.join(BASE_DIR, "checkpoint", "iggt_checkpoint.pth")
YOLO_PATH = os.path.join(BASE_DIR, "checkpoint", "yolov8l-world.pt")
# SAM_PATH = os.path.join(BASE_DIR, "checkpoint", "mobile_sam.pt")
SAM_PATH = os.path.join(BASE_DIR, "checkpoint", "sam_l.pt")

TARGET_DIR = "./iggt_demo/demo10"
SAVE_DIR = "./50nums_iggt_v7_8_0428_onetime/room0"

# ── Dataset 선택 (replica | ai2thor) ─────────────────────────────────────────
# DATASETS[type] 스펙을 통해 경로/cam_params/scene/save_root를 일원화.
# 신규 데이터셋 추가 시 entry만 추가하면 v7_5 로더가 그대로 흡수.
DATASET_TYPE = "ai2thor"

DATASETS = {
    "replica": {
        "root": DATA_ROOT,
        "scene_id": "room0",
        "cam_params": "cam_params.json",
        "stride": 10,
        "save_root": "./50nums_iggt_v7_5_replica",
    },
    "ai2thor": {
        "root": DATA_ROOT,
        "scene_id": "FloorPlan",
        "cam_params": "cam_params_AI2THOR.json",
        "stride": 10,
        "save_root": "./50nums_iggt_v7_5_ai2thor",
    },
}

# Legacy aliases (하위호환 — 기존 코드에서 cfg.REPLICA_ROOT 등 참조 시 유효)
REPLICA_ROOT = DATASETS["replica"]["root"]
SCENE_ID = "room0"
STRIDE = DATASETS["replica"]["stride"]

# ── Chunk 처리 (v7) ──────────────────────────────────────────────────────────
CHUNK_SIZE = 50              # chunk당 프레임 수 (K)
CHUNK_OVERLAP = 0           # chunk 간 overlap 프레임 수
CROSS_CHUNK_CLIP_THRESH = 0.00   # cross-chunk 병합 CLIP sim threshold
CROSS_CHUNK_OVERLAP_THRESH = 0.70  # cross-chunk 병합 3D overlap threshold
CLASS_SIM_THRESH = 0.80              # class name text similarity threshold (Phase 5 merge용)

# ── IGGT ──────────────────────────────────────────────────────────────────────
IMAGE_SIZE = (504, 336)  # (width, height) — IGGT 입력 해상도
FEAT_DIM = 8             # part_feat 차원

# ── Detection (YOLO-World + SAM) ──────────────────────────────────────────────
YOLO_CONF = 0.10

CLASSES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scannet200_classes.txt")
with open(CLASSES_FILE, "r") as f:
    CLASSES = [line.strip() for line in f if line.strip()]


SKIP_BG_CLASSES = ["wall", "floor", "ceiling"]
# SKIP_BG_CLASSES = ["wall", "ceiling"] # floor 바닥 기준을 알기 위해서 

# ── Mask 필터링 ───────────────────────────────────────────────────────────────
MASK_CONF_THRESHOLD = 0.25     # mask confidence 최소 조건 (concept-graphs 동일)
SAM_PRED_IOU_THRESH = 0.88     # SAM 마스크 품질 예측값 threshold (HOV-SG 동일)
MASK_AREA_THRESHOLD = 25       # 최소 mask 픽셀 수
MAX_BBOX_AREA_RATIO = 0.5      # bbox 면적 / 이미지 면적 상한
MIN_POINTS_THRESHOLD = 16      # 최소 3D 유효 포인트 수

# ── Feature Pooling ───────────────────────────────────────────────────────────
POOL_METHOD = "weighted_mean"  # "weighted_mean" | "mean"

# ── Point Cloud 처리 ──────────────────────────────────────────────────────────
DOWNSAMPLE_VOXEL_SIZE = 0.010 # 0.025
OBJ_PCD_MAX_POINTS = 5000       # object당 최대 포인트 수
DBSCAN_REMOVE_NOISE = True
DBSCAN_MIN_POINTS = 10
DBSCAN_EPS = 0.1
# ── Matching (AND 조건) ───────────────────────────────────────────────────────
SPATIAL_THRESH = 0.40     # overlap 최소 조건 (포인트의 10% 이상 근접해야 후보) # 낮아지면 병합되는 경우가 있음
VISUAL_THRESH = 0.80     # IGGT feature cosine sim 최소 조건

# ── v7_8 ─────────────────────────────────────────────────────────────────────
V7_8_CHUNK_SIZE = 50     # frame을 N개씩 chunk로 분리. 각 chunk 내부에서만 local 누적.

# Mask/detection -> chunk-local 3D object matching
V7_8_MASK3D_MATCH_VISUAL_THRESH = 0.80      # IGGT feature cosine sim 최소 조건
V7_8_MASK3D_MATCH_SPATIAL_THRESH = 0.40     # detection point 중 object 근접점 비율 최소 조건
V7_8_MASK3D_MATCH_OVERLAP_DIST = 0.010      # 같은 위치로 보는 point 거리(m)

# Chunk-local duplicate merge
V7_8_LOCAL_DUP_VISUAL_THRESH = 0.80         # IGGT feature cosine sim 최소 조건
V7_8_LOCAL_DUP_OVERLAP_THRESH = 0.70        # 양방향 overlap 중 하나가 넘으면 merge
V7_8_LOCAL_DUP_OVERLAP_DIST = 0.010         # 같은 위치로 보는 point 거리(m)
V7_8_LOCAL_DUP_BBOX_GAP_MARGIN = 0.05       # bbox 사이 허용 gap(m)

# Cross-chunk local object graph edge
V7_8_CROSS_EDGE_VISUAL_THRESH = 0.80        # local-local IGGT feature cosine sim 최소 조건
V7_8_CROSS_EDGE_SPATIAL_THRESH = 0.40       # 양방향 max overlap 최소 조건 ##이거 0.7 까지해도 될듯 
V7_8_CROSS_EDGE_OVERLAP_DIST = 0.010        # 같은 위치로 보는 point 거리(m)
V7_8_CROSS_EDGE_BBOX_GAP_MARGIN = 0.05      # bbox 사이 허용 gap(m)

# Final global overlap + class merge
V7_8_FINAL_MERGE_OVERLAP_THRESH = 0.40      # 양방향 max overlap 최소 조건
V7_8_FINAL_MERGE_OVERLAP_DIST = 0.010       # 같은 위치로 보는 point 거리(m)
V7_8_FINAL_MERGE_BBOX_GAP_MARGIN = 0.05     # bbox 사이 허용 gap(m)
V7_8_FINAL_MERGE_CLASS_SIM_THRESH = 0.80    # class name text similarity 최소 조건

# ── v7_8 Phase 10 (suspicious filter) ─────────────────────────────────────────
# Trigger (OR): n_points 적거나 / clip_label 없거나 / 관측 횟수 적은 객체만 GPT
V7_8_PHASE10_NPOINTS_THRESH    = 100   # n_points < 이 값이면 suspicious
V7_8_PHASE10_NOBS_THRESH       = 2     # num_detections <= 이 값이면 suspicious
# (multi-view escalation 제거 — 항상 top-1 single-view 호출)

# Per-object z-extent percentile (outlier-robust replacement for AABB z).
# z_min_robust = percentile_LOW of pcd z; z_max_robust = percentile_HIGH.
# Used by all spatial-reasoning helpers via static_classifier.get_z_extent().
#
# Toggle: when False, robust z is NOT computed and the helper falls back to
# raw AABB bbox z everywhere (= original behavior, no behavioral change).
V7_8_USE_ROBUST_Z              = False
V7_8_Z_PERCENTILE_LOW          = 2.0
V7_8_Z_PERCENTILE_HIGH         = 98.0

# Stage 2 surface-mounted filter — cuts cross-surface false neighbors
# (e.g., blinds-on-wall vs ceiling-light, wall-mirror vs floor-rug).
# Geometric heuristic (no label parsing): classifies seed/candidate as
# "wall" / "ceiling" / "floor" / None (free-standing) based on bbox
# dimensions and z position. When both classified and DIFFER → drop.
# Default OFF (no behavioral change). Set True to enable.
V7_8_PHASE10_SURFACE_FILTER_ENABLED = False
V7_8_PHASE10_CEILING_NEAR_M       = 0.20  # z_max within this of ceiling_z → ceiling candidate
V7_8_PHASE10_CEILING_MAX_DZ_M     = 0.30  # AND dz < this → ceiling-mounted (excludes
                                          # tall things like blinds reaching ceiling)
V7_8_PHASE10_FLOOR_NEAR_M         = 0.05  # z_min within this of floor_z → floor candidate
V7_8_PHASE10_FLOOR_THIN_DZ_M      = 0.05  # AND dz < this → floor-mounted (rug/mat)
V7_8_PHASE10_WALL_THIN_M          = 0.10  # one xy axis < this → wall candidate
V7_8_PHASE10_WALL_MIN_DZ_M        = 0.30  # AND dz > this → tall wall-mounted
                                          # (excludes thin books on tables)
V7_8_PHASE10_WALL_MIN_ELEVATION_M = 0.50  # AND z_min > floor_z + this → wall

# ── v7_8 Phase 10 — Orphan spatial grouping (Step K_v7_8) ────────────────────
# 어느 anchor-static 그룹에도 안 묶인 객체(solo static + orphan dynamic + uncoverable
# child)를 type 무관 spatial 이웃과 묶음. Edge 추론 시 seed를 red로 두고 이웃 colored.
V7_8_PHASE10_SOLO_RADIUS_MIN    = 0.25 # 후보 검색 반경 하한 (m). 작은 객체용 안전망.
V7_8_PHASE10_SOLO_RADIUS_MAX    = 1.2  # 후보 검색 반경 상한 (m). 큰 객체 폭주 방지.
V7_8_PHASE10_SOLO_RADIUS_SCALE  = 1.0  # threshold = SCALE × seed.bbox_diag (clip)
V7_8_PHASE10_SOLO_MAX_NEIGHBORS = 4    # 0430 변경: 7→4 (GPT 정확도↑, none 응답↓)
V7_8_PHASE10_SOLO_MAX_KEYFRAMES = 50   # 0502: 1→50. set-cover greedy 가 모든 coverable orphan 커버하기 충분한 상한.

# ── v7_8 Phase 10 — Overlay 가시성 (MLLM hallucination 완화) ──────────────────
# Overlay rendering — Validity (Step A) vs Edge (Step I/J/K) 분리.
#
# Validity 는 단일 객체 (RED) 만 강조하고 텍스처를 살려야 정확한 valid/invalid
# 판정이 가능 → fill α 매우 낮게.
# Edge 는 멀티-컬러로 객체 식별이 핵심 → 모든 객체 동일하게 fill α 적당히 진하게.
# 양쪽 모두 contour 는 객체 크기에 따라 adaptive (sqrt(area)/50 → [1, MAX]).
# TINY_AREA_PX 미만 mask 는 contour 생략 (얇은 선이 작은 객체를 가리는 것 방지).
#
# Validity (Step A — single RED highlight)
# Dual-image (raw + overlay) is ON, so the raw view preserves texture and
# we can let the overlay fill be more clearly visible without obscuring it.
V7_8_PHASE10_VALIDITY_FILL_ALPHA      = 0.25  # raw 가 텍스처를 보존하니 선명하게
V7_8_PHASE10_VALIDITY_SMALL_ALPHA     = 0.30  # 작은 객체 부스트
V7_8_PHASE10_VALIDITY_SMALL_AREA_PX   = 400
V7_8_PHASE10_VALIDITY_ADAPTIVE_THICK  = True
V7_8_PHASE10_VALIDITY_MAX_THICK       = 3
V7_8_PHASE10_VALIDITY_TINY_AREA_PX    = 200
V7_8_PHASE10_VALIDITY_CONTOUR_THICK   = 2     # fallback when ADAPTIVE_THICK=False
V7_8_PHASE10_VALIDITY_DUAL_IMAGE      = True  # raw + overlay 두 장 전송

# Edge (Step I/J/K — multi-color group highlight)
V7_8_PHASE10_EDGE_FILL_ALPHA          = 0.25  # uniform large/small for color clarity
V7_8_PHASE10_EDGE_ADAPTIVE_THICK      = True
V7_8_PHASE10_EDGE_MAX_THICK           = 2
V7_8_PHASE10_EDGE_TINY_AREA_PX        = 200
V7_8_PHASE10_EDGE_CONTOUR_THICK       = 2     # fallback when ADAPTIVE_THICK=False
V7_8_PHASE10_EDGE_DUAL_IMAGE          = True  # 각 view 마다 raw + overlay pair

# ── v7_8 Phase 10 — Open-vocabulary edge prompt + 신뢰도 기반 dedup ──────────
# Closed vocab(8 relations) ↔ Open vocab(자유 phrase) 토글. Open이면 GPT가
# canonical 라벨로 cluster → 의미 중복 제거. 같은 (src,tgt)에 여러 canonical
# relation이 나오면 confidence 최고만 keep (off면 다중 허용).
V7_8_PHASE10_EDGE_OPEN_VOCAB         = True # True면 open-vocab prompt 사용
V7_8_PHASE10_EDGE_CONF_THRESH        = 0.5   # 이 이하 confidence edge는 drop
V7_8_PHASE10_DEDUP_SEMANTIC_GPT      = True  # open-vocab일 때 GPT canonical clustering 활성
V7_8_PHASE10_DEDUP_ONE_PER_PAIR      = True  # True면 (src,tgt) 한 쌍에 1 canonical relation만 (최고 conf)

# ── Post-processing ───────────────────────────────────────────────────────────
DENOISE_INTERVAL = 5         # 매 N 프레임마다 denoise (concept-graphs 방식, -1이면 비활성)
FILTER_INTERVAL = 5 #20     # 매 N 프레임마다 filter (-1이면 비활성, 최종 프레임에서만 수행)
MERGE_INTERVAL = 5 #20      # 매 N 프레임마다 merge duplicates
OBJ_MIN_POINTS = 0       # 최소 포인트 수
OBJ_MIN_DETECTIONS = 1   # 최소 관측 횟수 # 원래는 3인데 interver 바뀌면서 적용

# ── Duplicate Merge ───────────────────────────────────────────────────────────
MERGE_OVERLAP_THRESH = 0.70       # overlap 임계값
MERGE_VISUAL_SIM_THRESH = 0.80   # visual similarity 임계값
BBOX_GAP_MERGE_MARGIN = 0.05     # merge 후보 bbox 간 허용 gap(m). strict AABB보다 완화

# ── CLIP Top-K 선정 ──────────────────────────────────────────────────────
CLIP_TOPK = 5                    # 대표 mask 최대 개수
CLIP_COVERAGE_WEIGHT = 1.0       # score = α * coverage + (1-α) * yolo_conf
CLIP_VIS_THRESHOLD = 0.2         # depth occlusion check 허용 오차 (m)
CLIP_MIN_BBOX_SIZE = 10          # 최소 bbox 변 길이 (pixel)
CLIP_BLUR_SIGMA = 20             # soft masking용 gaussian blur sigma
OVERLAP_DIST_THRESH = 0.010
