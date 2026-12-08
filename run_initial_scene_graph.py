"""
run_initial_scene_graph.py
(formerly run_instance_clip_mapping_v7_8_only_spatialoverlap_dbscan_merge_kf_semseg_export_for_crop.py)
======================================================================
`_dbscan_merge.py` 변형 — **KeySG-style keyframe 모드**.

chunk 내부에서 IGGT raw feature 로 keyframe 을 선택하고
**keyframe 만 전체 파이프라인 통과** (YOLO + SAM + IGGT feature pool + PCD).
비-keyframe frame 은 detection 자체를 스킵 → raw mask 수가 N_kf / N_frame
배율로 감소. 매칭/누적/merge O(N²) 비용 동반 감소.

변경점 (vs _dbscan_merge):
  - Detection 대상: 모든 frame → keyframe 만
    (FPS in IGGT mean-pooled feature space + variance boost)
  - 비-keyframe frame 은 detect_frame 호출 안 함, PCD 누적도 안 함
  - mask_object_map 에도 keyframe entry 만 들어감
  - 매칭/누적/denoise/filter/merge/cross-chunk merge/Phase 7 로직 동일
    (단지 입력 frame 수만 줄어든 셈)

Tuning (모듈 상단):
  KEYFRAMES_DENOM=4, VARIANCE_BOOST=3 → chunk_size=50 일 때 ~15 keyframe

[원본 _dbscan_merge docstring 이하]
`run_instance_clip_mapping_v7_8_only_spatialoverlap.py` 변형:
concept-graphs 처럼 **association-style merge 에서는 DBSCAN 을 돌리지 않는다**.

변경점 (vs only_spatialoverlap):
  - Frame 내 detection → matched object merge (line 875): DBSCAN skip
    (cg `merge_detections_to_objects(run_dbscan=False)` 와 대응)
  - Cross-chunk multi-way merge (line 1083): DBSCAN skip
    (cross-chunk edge 는 spatial overlap gate 로 이미 association 확정 → merge
     자체는 voxel downsample 만 적용)
  - Periodic merge_duplicates (line 923): DBSCAN **유지**
    (overlap-based dedup → cg `merge_objects(run_dbscan=True)` 와 대응)
  - Phase 7 final overlap+class merge (line 1435): DBSCAN **유지**
  - Detection 생성 시 `create_detection` 내부 DBSCAN, periodic `process_pcd`
    denoise (DENOISE_INTERVAL) 는 그대로 유지.

[원본 v7_8 only_spatialoverlap docstring 이하]
v7_8 (YOLO + Alpha-CLIP labeling) + alignment 없는 chunk 별 IGGT
+ **순수 spatial-only** cross-chunk merge (semantic class_sim 미사용).

`run_instance_clip_mapping_v7_8_spatialoverlap.py` 에서 cross-chunk merge 의
semantic class_sim AND 조건을 제거한 롤백 버전.

v7_8 와 차이:
  - Phase 3: IGGT alignment (Procrustes) → chunk 별 독립 inference, alignment 없음
             compute_chunked_part_feat_unaligned 사용
  - Cross-chunk merge: visual sim 비활성 (V7_8_CROSS_EDGE_VISUAL_THRESH = -1.0)
  - Cross-chunk merge: semantic class sim 미사용 (롤백; v7_8_spatialoverlap 와 차이)
  - Cross-chunk spatial threshold: 0.60 (semantic 보완 없으니 엄격)
  - Within-chunk 매칭: IGGT feature 그대로 사용 (chunk 내부 같은 batch 라 일관)
  - Phase 6/7/8/9: v7_8 동일 (Alpha-CLIP class sim + spatial)

config: mapping/config_v7_8_only_spatialoverlap.py (config.py 직접 복사, 자립)

[원본 v7_8 docstring 이하]
run_instance_clip_mapping_v7_8.py
==================================
Instance Feature Only 3D Object Mapping + Alpha-CLIP Label (v7.8).

vs v7.7
-------
- v7_7: 200 frames flat-loop → 단일 누적 평균이 instance contamination 위험.
- v7_8: 프레임을 `cfg.V7_8_CHUNK_SIZE` 단위 chunk로 분리 후 chunk 내부에서만
  매칭/누적(local objects). 모든 chunk 종료 후 **한 번의 graph-based N-to-M merge**:
  - 모든 chunk의 local objects를 단일 풀에 모음
  - **bbox AABB 교차 prefilter** → 후보쌍만 spatial+visual 계산 (속도 보호)
  - (spatial ≥ τ_s AND visual ≥ τ_v) 만족 시 edge 생성
  - **Connected Components** → 한 그룹 = 한 global object (multi-way merge)
- Phase 10: v7_8 trigger (n_points/label/n_obs, margin 미사용) +
  adaptive view (single → 부족하면 multi). V7_8_SKIP_CLASSIFICATION=1로 스킵.

Pipeline
--------
  Phase 1.  Data load (same as v7_7).
  Phase 2.  Anchor selection (FPS on poses + Laplacian quality filter).
  Phase 3.  Chunked IGGT inference + Procrustes alignment → unified part_feat.
  Phase 4.  Detection model init (YOLO + SAM).
  Phase 5.  CHUNKED frame loop: per-chunk local accumulator → cross-chunk merge.
  Phase 6.  Class similarity matrix (Alpha-CLIP text encoder).
  Phase 7.  Final overlap + class merge.
  Phase 8.  Top-K + Alpha-CLIP feature + label.
  Phase 9.  Export (GLB / JSON / PLY / keyframes / object_masks).
"""

import gc
import json
import logging
import math
import os
import sys
import time
import uuid
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree
from tqdm import tqdm

# ── IGGT 모델 ───────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "iggt"))
from iggt.models.vggt import IGGT

# ── Mapping modules (기존, 그대로 사용) ────────────────────────────────────
from mapping import pipeline_config as cfg
from mapping import pcd_utils as _pcd_utils
from mapping.detector import mask_subtract_contained
from mapping.detector_llmdet import init_llmdet_sam2, detect_frame_llmdet
from mapping.geometric_matching import (
    match_detections_to_objects,
    merge_duplicate_objects,
)
from mapping.feature_pooling import pool_features, pool_features_ab
from mapping.pcd_utils import create_masked_pcd, process_pcd
from mapping.object_manager import (
    create_detection,
    merge_into,
    filter_objects,
    merge_duplicates,
    _cap_points,
)
from mapping.similarity import compute_visual_sim
from mapping.export import (
    export_object_glb,
    export_scene_tsdf_mesh_glb,
    export_rgb_glb,
    export_pcd,
    export_object_nodes,
    save_frame_mask_vis,
    save_frame_raw_masks,
    save_object_masks,
)
from mapping.clip_utils import (
    invert_mask_object_map,
    save_clip_features,
    save_keyframe_info,
    select_topk_masks,
    _load_original_image,
    _resize_mask_to_image,
)
from mapping.alpha_clip_utils import (
    init_alpha_clip_model,
    encode_alpha_clip,
    compute_alpha_clip_features,
    compute_class_sim_matrix,
)

# ── v7_7/v7_8 shared modules ────────────────────────────────────────────────
from mapping.feature_alignment import (
    compute_unified_part_feat,                # legacy (Procrustes) - 사용 안 함
    compute_chunked_part_feat_unaligned,      # ★ 본 버전이 사용
)
from mapping.alpha_clip_utils_v7_7 import assign_alpha_clip_labels_v7_7
from mapping.classify_objects_v7_8 import run_classification_pipeline_v7_8

ALPHA_CLIP_CKPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "checkpoint", "clip_l14_grit20m_fultune_2xe.pth",
)


# ─────────────── v7_7 전용 설정 (mapping/config.py 수정 X) ───────────────────

# Anchor / chunk config — IGGT inference 용
ANCHOR_K        = 10
IGGT_CHUNK_SIZE = 50              # K_anchor + new = chunk total
POSE_ALPHA      = 1.0             # m
POSE_BETA       = 0.5             # rad
QUALITY_TRIM_PCT = 30.0

# v7.5: Adaptive DBSCAN 스위치 (v7_5 기본값 유지)
USE_ADAPTIVE_DBSCAN = True
KEEP_CLUSTER_MIN_RATIO: Optional[float] = None
_pcd_utils.KEEP_CLUSTER_MIN_RATIO = KEEP_CLUSTER_MIN_RATIO
_pcd_utils.ADAPTIVE_EPS_MODE = os.environ.get(
    "SGGT_ADAPTIVE_EPS_MODE", "sggt_clamped"
)
_pcd_utils.ADAPTIVE_EPS_MAX_POINTS = int(os.environ.get(
    "SGGT_ADAPTIVE_EPS_MAX_POINTS", "2000"
))

# v7_8 (mod): process_pcd 정책 — DBSCAN 후 **largest cluster 1개만** 유지.
# 한 객체가 occlusion/depth gap 으로 여러 fragment 로 쪼개진 경우 가장 큰 1개만 살리고
# 나머지 짜투리는 버림 (snowball / bridge 방지). keep_ratio >= 1.0 이면 largest 외
# 모든 cluster 가 size threshold 미달 → 자연 컷.
# 이전(v7_7) 동작을 원하면 V7_7_KEEP_RATIO=0.10 으로 env override.
KEEP_CLUSTER_RATIO_V7_7  = float(os.environ.get("V7_7_KEEP_RATIO", "1.01"))
MAX_FRAGMENT_DIST_V7_7   = float(os.environ.get("V7_7_FRAG_DIST", "1.5"))

def _dbscan_eps_arg() -> Optional[float]:
    return None if USE_ADAPTIVE_DBSCAN else cfg.DBSCAN_EPS


# concept-graphs 처럼 association-style merge 에서는 DBSCAN 미적용.
# voxel downsample 만 적용되어 비용 절감 + fragment 컷은 periodic denoise / final
# overlap merge 에서 일괄 처리.
ASSOC_MERGE_DBSCAN = False


# ─────────────── RAM++ tag pool (run 단위 module-level state) ──────────────
# RAM++ mode 에서 free-form tag 가 들어오므로 글로벌 string→int 매핑 유지.
# classes 인자가 필요한 곳 (merge_into, _get_class_name 등) 에 _TAG_POOL 전달.
_TAG_POOL: List[str] = []
_TAG_TO_IDX: Dict[str, int] = {}


def _reset_tag_pool() -> None:
    """run_pipeline 시작 시 호출. cfg.CLASSES 로 초기화."""
    global _TAG_POOL, _TAG_TO_IDX
    _TAG_POOL = list(cfg.CLASSES)
    _TAG_TO_IDX = {t.lower().strip(): i for i, t in enumerate(_TAG_POOL)}


def _register_tag(tag: str) -> int:
    """tag 문자열 → 글로벌 안정 int idx. 없으면 추가."""
    key = tag.lower().strip() if isinstance(tag, str) else str(tag)
    if key in _TAG_TO_IDX:
        return _TAG_TO_IDX[key]
    _TAG_TO_IDX[key] = len(_TAG_POOL)
    _TAG_POOL.append(tag.strip() if isinstance(tag, str) else str(tag))
    return _TAG_TO_IDX[key]


# ─────────────── KeySG-style Keyframe 모드 설정 ──────────────────────────
# chunk 안에서 IGGT raw feature 의 frame-level mean-pooled (D,) 벡터로
# FPS in feature space + variance boost 로 keyframe 선택.
# Keyframe 만 detection/PCD/매칭에 참여. 비-keyframe 은 완전 스킵.

# Keyframe 개수: K = ceil(chunk_size / KEYFRAMES_DENOM) + VARIANCE_BOOST
# chunk_size=50 일 때 25 + 3 = 28 keyframe.
KEYFRAMES_DENOM = 2              # K_fps = ceil(chunk_size / KEYFRAMES_DENOM)
VARIANCE_BOOST  = 3              # 추가로 feature 변화 큰 frame N 개 보강
MIN_KEYFRAMES   = 3              # chunk 가 매우 짧을 때 하한
KEYFRAME_YOLO_CONF = None        # None 이면 cfg.YOLO_CONF 사용. 낮춰서 recall↑ 가능


# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

torch.set_grad_enabled(False)
torch.backends.cuda.enable_cudnn_sdp(False)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ════════════════════════════════════════════════════════════════════════════
# GT 데이터 로드 (v7_5에서 그대로 복사 — 격리 위해 이 파일에 정의)
# ════════════════════════════════════════════════════════════════════════════

def _load_cam_params(cam_params_path: str) -> Tuple[np.ndarray, int, int, float]:
    with open(cam_params_path, "r", encoding="utf-8") as f:
        camera = json.load(f)["camera"]
    K = np.eye(3, dtype=np.float32)
    K[0, 0] = float(camera["fx"])
    K[1, 1] = float(camera["fy"])
    K[0, 2] = float(camera["cx"])
    K[1, 2] = float(camera["cy"])
    return K, int(camera["w"]), int(camera["h"]), float(camera["scale"])


def _scale_intrinsics(K: np.ndarray, out_h: int, out_w: int, in_h: int, in_w: int) -> np.ndarray:
    scaled = K.copy().astype(np.float32)
    scaled[0, 0] *= out_w / float(in_w)
    scaled[1, 1] *= out_h / float(in_h)
    scaled[0, 2] *= out_w / float(in_w)
    scaled[1, 2] *= out_h / float(in_h)
    return scaled


def _load_poses_c2w(trajectory_path: str) -> np.ndarray:
    poses = []
    with open(trajectory_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            values = np.fromstring(line, sep=" ", dtype=np.float32)
            if values.size != 16:
                raise ValueError(
                    f"Pose line {idx+1} in {trajectory_path} has {values.size} values, expected 16"
                )
            poses.append(values.reshape(4, 4))
    if not poses:
        raise ValueError(f"No poses found in {trajectory_path}")
    return np.stack(poses, axis=0)


def _invert_se3(pose: np.ndarray) -> np.ndarray:
    rot = pose[:3, :3]
    trans = pose[:3, 3:4]
    rot_inv = rot.T
    trans_inv = -rot_inv @ trans
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = rot_inv
    out[:3, 3:4] = trans_inv
    return out


def _preprocess_poses_relative(poses_c2w: np.ndarray) -> np.ndarray:
    first_inv = _invert_se3(poses_c2w[0])
    return np.stack([first_inv @ pose for pose in poses_c2w], axis=0)


def _resolve_dir(target_dir: str, candidates: Tuple[str, ...], kind: str) -> str:
    for name in candidates:
        path = os.path.join(target_dir, name)
        if os.path.isdir(path):
            return path
    raise RuntimeError(f"Missing GT {kind} directory under {target_dir}.")


def _resolve_file(target_dir: str, candidates: Tuple[str, ...], kind: str) -> str:
    for name in candidates:
        path = os.path.join(target_dir, name)
        if os.path.isfile(path):
            return path
    raise RuntimeError(f"Missing GT {kind} file under {target_dir}.")


def _unproject_depth_to_world(depth, intrinsic, pose_c2w):
    height, width = depth.shape
    v, u = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    z = depth.astype(np.float32)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    cam_points = np.stack([x, y, z], axis=-1)
    cam_points_h = np.concatenate(
        [cam_points, np.ones((height, width, 1), dtype=np.float32)], axis=-1,
    )
    world_points = cam_points_h @ pose_c2w.T
    return world_points[..., :3].astype(np.float32)


def load_gt_data(target_dir: str) -> Dict:
    logger.info("Loading GT geometry data...")
    image_dir = _resolve_dir(target_dir, ("images", "iamges"), "image")
    depth_dir = _resolve_dir(target_dir, ("depths", "depth", "gt_depth"), "depth")
    traj_path = _resolve_file(target_dir, ("trajectory.txt", "num12_trajectory.txt"), "trajectory")
    cam_path = _resolve_file(target_dir, ("cam_params.json",), "camera parameter")

    image_paths = sorted(p for p in (os.path.join(image_dir, n) for n in sorted(os.listdir(image_dir))) if os.path.isfile(p))
    depth_paths = sorted(p for p in (os.path.join(depth_dir, n) for n in sorted(os.listdir(depth_dir))) if os.path.isfile(p))
    if not image_paths:
        raise RuntimeError(f"No images found in {image_dir}")
    if len(image_paths) != len(depth_paths):
        raise RuntimeError(f"GT mismatch: images={len(image_paths)}, depths={len(depth_paths)}")

    poses_c2w = _load_poses_c2w(traj_path)
    poses_c2w = _preprocess_poses_relative(poses_c2w)
    if len(poses_c2w) != len(image_paths):
        raise RuntimeError(f"GT mismatch: images={len(image_paths)}, poses={len(poses_c2w)}")

    base_K, orig_w, orig_h, depth_scale = _load_cam_params(cam_path)
    resize_w, resize_h = cfg.IMAGE_SIZE
    scaled_K = _scale_intrinsics(base_K, resize_h, resize_w, orig_h, orig_w)

    gt_depths, gt_extrinsics, gt_world_points = [], [], []
    for depth_path, pose_c2w in zip(depth_paths, poses_c2w):
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Failed to read GT depth: {depth_path}")
        depth = depth.astype(np.float32)
        depth = cv2.resize(depth, (resize_w, resize_h), interpolation=cv2.INTER_NEAREST)
        depth = depth / float(depth_scale)
        depth[~np.isfinite(depth)] = 0.0
        world_pts = _unproject_depth_to_world(depth, scaled_K, pose_c2w)
        gt_depths.append(depth)
        gt_extrinsics.append(pose_c2w[:3].astype(np.float32))
        gt_world_points.append(world_pts.astype(np.float32))

    gt_data = {
        "gt_depth":        np.stack(gt_depths, axis=0),
        "gt_extrinsic":    np.stack(gt_extrinsics, axis=0),
        "gt_world_points": np.stack(gt_world_points, axis=0),
        "image_paths":     image_paths,
        "depth_paths":     depth_paths,
        "traj_path":       traj_path,
        "stride":          1,
        "intrinsic":       scaled_K,
    }
    logger.info(f"GT geometry loaded: frames={len(image_paths)}, "
                f"depth_shape={gt_data['gt_depth'].shape}")
    from mapping.coord_align import gravity_align_gt_data
    gt_data = gravity_align_gt_data(
        gt_data, target_axis=cfg.TARGET_UP_AXIS, enabled=cfg.ENABLE_GRAVITY_ALIGN,
        floor_to_zero=cfg.FLOOR_TO_ZERO,
    )
    return gt_data


def load_sequence_data(dataset_spec: Dict, label: Optional[str] = None) -> Dict:
    root = dataset_spec["root"]
    scene_id = dataset_spec["scene_id"]
    cam_name = dataset_spec.get("cam_params", "cam_params.json")
    stride = int(dataset_spec.get("stride", 1))
    tag = label or scene_id
    logger.info(f"Loading sequence data: {tag} (stride={stride})...")

    scene_dir = os.path.join(root, scene_id)
    results_dir = os.path.join(scene_dir, "results")
    traj_path = os.path.join(scene_dir, "traj.txt")
    cam_path = os.path.join(root, cam_name)

    if not os.path.isdir(results_dir):
        raise RuntimeError(f"Missing results dir: {results_dir}")
    if not os.path.isfile(traj_path):
        raise RuntimeError(f"Missing trajectory file: {traj_path}")
    if not os.path.isfile(cam_path):
        raise RuntimeError(f"Missing cam_params file: {cam_path}")

    all_frames = sorted([f for f in os.listdir(results_dir) if f.startswith("frame") and f.endswith(".jpg")])
    all_depths = sorted([f for f in os.listdir(results_dir) if f.startswith("depth") and f.endswith(".png")])
    image_paths = [os.path.join(results_dir, f) for f in all_frames[::stride]]
    depth_paths = [os.path.join(results_dir, f) for f in all_depths[::stride]]
    if len(image_paths) != len(depth_paths):
        raise RuntimeError(f"{tag} mismatch: images={len(image_paths)}, depths={len(depth_paths)}")

    poses_c2w = _load_poses_c2w(traj_path)[::stride]
    poses_c2w = _preprocess_poses_relative(poses_c2w)
    if len(poses_c2w) != len(image_paths):
        raise RuntimeError(f"{tag} mismatch: images={len(image_paths)}, poses={len(poses_c2w)}")

    base_K, orig_w, orig_h, depth_scale = _load_cam_params(cam_path)
    resize_w, resize_h = cfg.IMAGE_SIZE
    scaled_K = _scale_intrinsics(base_K, resize_h, resize_w, orig_h, orig_w)

    gt_depths, gt_extrinsics, gt_world_points = [], [], []
    for depth_path, pose_c2w in zip(depth_paths, poses_c2w):
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Failed to read depth: {depth_path}")
        depth = depth.astype(np.float32)
        depth = cv2.resize(depth, (resize_w, resize_h), interpolation=cv2.INTER_NEAREST)
        depth = depth / float(depth_scale)
        depth[~np.isfinite(depth)] = 0.0
        world_pts = _unproject_depth_to_world(depth, scaled_K, pose_c2w)
        gt_depths.append(depth)
        gt_extrinsics.append(pose_c2w[:3].astype(np.float32))
        gt_world_points.append(world_pts.astype(np.float32))

    gt_data = {
        "gt_depth":        np.stack(gt_depths, axis=0),
        "gt_extrinsic":    np.stack(gt_extrinsics, axis=0),
        "gt_world_points": np.stack(gt_world_points, axis=0),
        "image_paths":     image_paths,
        "depth_paths":     depth_paths,
        "traj_path":       traj_path,
        "stride":          stride,
        "intrinsic":       scaled_K,
    }
    logger.info(f"{tag} loaded: scene={scene_id}, frames={len(image_paths)}")
    from mapping.coord_align import gravity_align_gt_data
    gt_data = gravity_align_gt_data(
        gt_data, target_axis=cfg.TARGET_UP_AXIS, enabled=cfg.ENABLE_GRAVITY_ALIGN,
        floor_to_zero=cfg.FLOOR_TO_ZERO,
    )
    return gt_data


# ════════════════════════════════════════════════════════════════════════════
# Replica-Dataset (ScanNet-style sequence) loader
#   - Bound to this script only (do NOT import from mapping/).
#   - Reads <root>/<scene_id>/sequence/{_info.txt, frame-*.color.jpg,
#     frame-*.depth.pgm, frame-*.pose.txt}.
#   - Intrinsics + depth shift come from _info.txt (no external JSON).
# ════════════════════════════════════════════════════════════════════════════

def _parse_replica_v2_info(info_path: str) -> Dict:
    info: Dict[str, str] = {}
    with open(info_path, "r", encoding="utf-8") as f:
        for line in f:
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            info[key.strip()] = val.strip()
    if not info:
        raise RuntimeError(f"Empty/invalid info file: {info_path}")

    color_w = int(info["m_colorWidth"])
    color_h = int(info["m_colorHeight"])
    depth_w = int(info["m_depthWidth"])
    depth_h = int(info["m_depthHeight"])
    depth_shift = float(info["m_depthShift"])

    flat = np.fromstring(info["m_calibrationColorIntrinsic"], sep=" ", dtype=np.float32)
    if flat.size != 16:
        raise RuntimeError(f"Bad m_calibrationColorIntrinsic in {info_path}")
    K_full = flat.reshape(4, 4)
    K = np.eye(3, dtype=np.float32)
    K[0, 0] = K_full[0, 0]
    K[1, 1] = K_full[1, 1]
    K[0, 2] = K_full[0, 2]
    K[1, 2] = K_full[1, 2]

    return {
        "K": K,
        "color_w": color_w, "color_h": color_h,
        "depth_w": depth_w, "depth_h": depth_h,
        "depth_shift": depth_shift,
    }


def _load_replica_v2_pose(pose_path: str) -> np.ndarray:
    pose = np.loadtxt(pose_path, dtype=np.float32)
    if pose.shape != (4, 4):
        raise RuntimeError(f"Bad pose shape {pose.shape} in {pose_path}")
    return pose


def load_replica_v2_data(dataset_spec: Dict, label: Optional[str] = None) -> Dict:
    root = dataset_spec["root"]
    scene_id = dataset_spec["scene_id"]
    stride = int(dataset_spec.get("stride", 1))
    tag = label or scene_id
    logger.info(f"Loading replica_v2 sequence: {tag} (stride={stride})...")

    seq_dir = os.path.join(root, scene_id, "sequence")
    info_path = os.path.join(seq_dir, "_info.txt")
    if not os.path.isdir(seq_dir):
        raise RuntimeError(f"Missing sequence dir: {seq_dir}")
    if not os.path.isfile(info_path):
        raise RuntimeError(f"Missing _info.txt: {info_path}")

    info = _parse_replica_v2_info(info_path)
    base_K = info["K"]
    orig_w, orig_h = info["color_w"], info["color_h"]
    depth_w, depth_h = info["depth_w"], info["depth_h"]
    depth_shift = info["depth_shift"]

    color_files = sorted(f for f in os.listdir(seq_dir)
                         if f.startswith("frame-") and f.endswith(".color.jpg"))
    if not color_files:
        raise RuntimeError(f"No color frames in {seq_dir}")
    color_files = color_files[::stride]

    image_paths: List[str] = []
    depth_paths: List[str] = []
    poses_c2w: List[np.ndarray] = []
    for cf in color_files:
        prefix = cf[:-len(".color.jpg")]
        depth_path = os.path.join(seq_dir, f"{prefix}.depth.pgm")
        pose_path = os.path.join(seq_dir, f"{prefix}.pose.txt")
        if not os.path.isfile(depth_path):
            raise RuntimeError(f"Missing depth for {cf}: {depth_path}")
        if not os.path.isfile(pose_path):
            raise RuntimeError(f"Missing pose for {cf}: {pose_path}")
        pose = _load_replica_v2_pose(pose_path)
        if not np.all(np.isfinite(pose)):
            logger.warning(f"Skipping {cf}: non-finite pose")
            continue
        image_paths.append(os.path.join(seq_dir, cf))
        depth_paths.append(depth_path)
        poses_c2w.append(pose)

    if not image_paths:
        raise RuntimeError(f"All frames filtered out for {tag}")

    poses_c2w_arr = np.stack(poses_c2w, axis=0)
    poses_c2w_arr = _preprocess_poses_relative(poses_c2w_arr)

    resize_w, resize_h = cfg.IMAGE_SIZE
    scaled_K = _scale_intrinsics(base_K, resize_h, resize_w, orig_h, orig_w)

    gt_depths, gt_extrinsics, gt_world_points = [], [], []
    for depth_path, pose_c2w in zip(depth_paths, poses_c2w_arr):
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Failed to read depth: {depth_path}")
        depth = depth.astype(np.float32)
        if (depth.shape[0], depth.shape[1]) != (depth_h, depth_w):
            logger.warning(f"Depth shape {depth.shape} != info ({depth_h},{depth_w}) for {depth_path}")
        depth = cv2.resize(depth, (resize_w, resize_h), interpolation=cv2.INTER_NEAREST)
        depth = depth / float(depth_shift)
        depth[~np.isfinite(depth)] = 0.0
        world_pts = _unproject_depth_to_world(depth, scaled_K, pose_c2w)
        gt_depths.append(depth)
        gt_extrinsics.append(pose_c2w[:3].astype(np.float32))
        gt_world_points.append(world_pts.astype(np.float32))

    gt_data = {
        "gt_depth":        np.stack(gt_depths, axis=0),
        "gt_extrinsic":    np.stack(gt_extrinsics, axis=0),
        "gt_world_points": np.stack(gt_world_points, axis=0),
        "image_paths":     image_paths,
        "depth_paths":     depth_paths,
        "traj_path":       info_path,
        "stride":          stride,
        "intrinsic":       scaled_K,
    }
    logger.info(f"{tag} loaded: scene={scene_id}, frames={len(image_paths)}, "
                f"orig=({orig_h}x{orig_w}), depth_shift={depth_shift}")
    from mapping.coord_align import gravity_align_gt_data
    gt_data = gravity_align_gt_data(
        gt_data, target_axis=cfg.TARGET_UP_AXIS, enabled=cfg.ENABLE_GRAVITY_ALIGN,
        floor_to_zero=cfg.FLOOR_TO_ZERO,
    )
    return gt_data


# ════════════════════════════════════════════════════════════════════════════
# IGGT 모델 로드
# ════════════════════════════════════════════════════════════════════════════

def _align_state_dicts(model_state_dict: Dict, ckpt_state_dict: Dict) -> Dict:
    result = {}
    ckpt_keys = list(ckpt_state_dict.keys())
    for model_key, model_weight in model_state_dict.items():
        if model_key in ckpt_state_dict:
            ckpt_weight = ckpt_state_dict[model_key]
            if model_weight.shape == ckpt_weight.shape:
                result[model_key] = ckpt_weight
                ckpt_keys.remove(model_key)
    return result


def load_iggt_model(model_path: str) -> IGGT:
    logger.info("Loading IGGT model...")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    model = IGGT()
    state_dict = torch.load(model_path, map_location=DEVICE)
    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    state_dict = _align_state_dicts(model.state_dict(), state_dict)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model = model.to(DEVICE)
    logger.info("IGGT model loaded.")
    return model


# ════════════════════════════════════════════════════════════════════════════
# Matching helpers (v7_5에서 그대로 복사 — 격리)
# ════════════════════════════════════════════════════════════════════════════

def _compute_overlap_with_tree(det_pcd, obj_tree, overlap_dist_thresh: float) -> float:
    det_pts = np.asarray(det_pcd.points)
    if len(det_pts) == 0 or obj_tree is None:
        return 0.0
    dists, _ = obj_tree.query(det_pts, k=1)
    close_count = int((dists < overlap_dist_thresh).sum())
    return close_count / max(len(det_pts), 1)


def _check_bbox_overlap(bbox_a, bbox_b) -> bool:
    if bbox_a is None or bbox_b is None:
        return True
    a_min, a_max = np.asarray(bbox_a.min_bound), np.asarray(bbox_a.max_bound)
    b_min, b_max = np.asarray(bbox_b.min_bound), np.asarray(bbox_b.max_bound)
    if np.any(a_min > b_max) or np.any(b_min > a_max):
        return False
    return True


def match_instance_first(
    visual_sim: torch.Tensor,
    detections: List[Dict],
    objects: List[Dict],
    visual_thresh: float,
    spatial_thresh: float,
    overlap_dist_thresh: float,
) -> List[Optional[int]]:
    M = visual_sim.shape[0]
    matches: List[Optional[int]] = []
    obj_trees: Dict[int, Optional[cKDTree]] = {}
    for i in range(M):
        sorted_sims, sorted_indices = visual_sim[i].sort(descending=True)
        matched = False
        for sim_val, obj_idx in zip(sorted_sims, sorted_indices):
            if sim_val.item() <= visual_thresh:
                break
            oi = int(obj_idx)
            if not _check_bbox_overlap(detections[i].get("bbox"), objects[oi].get("bbox")):
                continue
            if oi not in obj_trees:
                pts = np.asarray(objects[oi]["pcd"].points)
                obj_trees[oi] = cKDTree(pts) if len(pts) > 0 else None
            overlap = _compute_overlap_with_tree(
                detections[i]["pcd"], obj_trees[oi], overlap_dist_thresh,
            )
            if overlap > spatial_thresh:
                matches.append(oi)
                matched = True
                break
        if not matched:
            matches.append(None)
    return matches


def _update_mask_object_map(mask_object_map: Dict, dup_id_mapping: dict) -> None:
    if not dup_id_mapping:
        return
    for frame_idx in list(mask_object_map.keys()):
        entries = mask_object_map[frame_idx]
        updated = []
        for entry in entries:
            mask, obj_id, conf = entry[0], entry[1], entry[2]
            new_id = dup_id_mapping.get(obj_id, obj_id)
            updated.append((mask, new_id, conf))
        merged = {}
        for mask, obj_id, conf in updated:
            if obj_id in merged:
                merged[obj_id] = (merged[obj_id][0] | mask, obj_id,
                                  max(merged[obj_id][2], conf))
            else:
                merged[obj_id] = (mask, obj_id, conf)
        mask_object_map[frame_idx] = list(merged.values())


def _compute_overlap_pcd(pcd_a, pcd_b, overlap_dist_thresh: float) -> float:
    pts_a = np.asarray(pcd_a.points)
    pts_b = np.asarray(pcd_b.points)
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0.0
    tree = cKDTree(pts_b)
    dists, _ = tree.query(pts_a, k=1)
    close_count = int((dists < overlap_dist_thresh).sum())
    return close_count / max(len(pts_a), 1)


# ════════════════════════════════════════════════════════════════════════════
# Export (v7_5 동일 — 격리 위해 복사)
# ════════════════════════════════════════════════════════════════════════════

def export_object_nodes_with_clip(objects: List[Dict],
                                   save_path: str,
                                   scene_meta: Optional[Dict] = None) -> None:
    nodes = []
    for idx, obj in enumerate(objects):
        node = {
            "index": idx,
            "id": str(obj["id"]),
            "num_detections": obj["num_detections"],
            "n_points": obj["n_points"],
            "frame_indices": obj["frame_indices"],
            "class_name": obj["class_name"],
            "inst_color": obj["inst_color"].tolist(),
        }
        bbox = obj.get("bbox")
        if bbox is not None:
            node["bbox_min"] = np.asarray(bbox.min_bound).tolist()
            node["bbox_max"] = np.asarray(bbox.max_bound).tolist()
        else:
            node["bbox_min"] = None
            node["bbox_max"] = None
        pcd = obj.get("pcd")
        if pcd is not None:
            pts = np.asarray(pcd.points)
            if len(pts) > 0:
                node["center"] = pts.mean(axis=0).tolist()
                # Outlier-robust z extent (pcd percentile). Computed only
                # when V7_8_USE_ROBUST_Z is True; otherwise stored as None
                # so static_classifier.get_z_extent falls back to raw AABB z
                # (= original behavior, no change downstream).
                if getattr(cfg, "V7_8_USE_ROBUST_Z", False):
                    z = pts[:, 2]
                    node["z_min_robust"] = float(
                        np.percentile(z, cfg.V7_8_Z_PERCENTILE_LOW)
                    )
                    node["z_max_robust"] = float(
                        np.percentile(z, cfg.V7_8_Z_PERCENTILE_HIGH)
                    )
                else:
                    node["z_min_robust"] = None
                    node["z_max_robust"] = None
            else:
                node["center"] = None
                node["z_min_robust"] = None
                node["z_max_robust"] = None
        else:
            node["center"] = None
            node["z_min_robust"] = None
            node["z_max_robust"] = None
        node["iggt_ft"] = obj["iggt_ft"].cpu().numpy().tolist()
        node["clip_label"] = obj.get("clip_label")
        node["clip_confidence"] = obj.get("clip_confidence", 0.0)
        node["clip_topk_frames"] = obj.get("clip_topk_frames", [])
        nodes.append(node)
    output = {"num_objects": len(nodes), "objects": nodes}
    if scene_meta is not None:
        output["scene_meta"] = scene_meta
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info(f"Object nodes JSON → {save_path}  ({len(nodes)} objects)")


def export_hovsg_semseg_feature_map(
    objects: List[Dict],
    save_dir: str,
    scene_name: str,
    coord_meta: Optional[Dict] = None,
    feature_key: str = "clip_feature",
) -> Optional[str]:
    """Export final SGGT objects in the feature-map layout expected by HOV-SG semseg eval.

    Required layout:
      semseg_eval_feature_map/mask_feats.pt
      semseg_eval_feature_map/objects/pcd_0.ply ...

    The feature is SGGT Alpha-CLIP visual feature (obj["clip_feature"]). The matching
    evaluator must therefore use Alpha-CLIP text features, not OpenCLIP text features.
    """
    eval_dir = os.path.join(save_dir, "semseg_eval_feature_map")
    objects_dir = os.path.join(eval_dir, "objects")
    os.makedirs(objects_dir, exist_ok=True)

    feats: List[np.ndarray] = []
    meta_objects: List[Dict] = []

    for out_idx, obj in enumerate(objects):
        pcd = obj.get("pcd")
        feat = obj.get(feature_key)
        if pcd is None or len(pcd.points) == 0:
            logger.warning(
                f"[semseg_export] skip object {out_idx}: empty point cloud"
            )
            continue
        if feat is None:
            logger.warning(
                f"[semseg_export] skip object {out_idx}: missing {feature_key}"
            )
            continue

        feat_arr = np.asarray(feat, dtype=np.float32)
        if feat_arr.ndim != 1 or feat_arr.size == 0:
            logger.warning(
                f"[semseg_export] skip object {out_idx}: invalid feature shape {feat_arr.shape}"
            )
            continue

        pcd_path = os.path.join(objects_dir, f"pcd_{len(feats)}.ply")
        o3d.io.write_point_cloud(pcd_path, pcd)
        feats.append(feat_arr)
        meta_objects.append({
            "export_index": len(feats) - 1,
            "source_index": int(obj.get("index", out_idx)),
            "id": str(obj.get("id")),
            "n_points": int(len(pcd.points)),
            "num_detections": int(obj.get("num_detections", 0)),
            "class_name": obj.get("class_name"),
            "clip_label": obj.get("clip_label"),
            "clip_confidence": float(obj.get("clip_confidence", 0.0)),
            "clip_topk_frames": [int(x) for x in obj.get("clip_topk_frames", [])],
        })

    if not feats:
        logger.warning("[semseg_export] no valid objects with Alpha-CLIP features; skipped")
        return None

    feat_array = np.stack(feats, axis=0).astype(np.float32)
    torch.save(torch.from_numpy(feat_array), os.path.join(eval_dir, "mask_feats.pt"))

    export_meta = {
        "scene_name": scene_name,
        "feature_type": "alpha_clip_visual",
        "feature_key": feature_key,
        "num_objects": len(meta_objects),
        "feature_shape": list(feat_array.shape),
        "coord_align": coord_meta or {},
        "layout": {
            "mask_feats": "mask_feats.pt",
            "objects_dir": "objects",
            "object_file_pattern": "pcd_{i}.ply",
        },
    }
    with open(os.path.join(eval_dir, "export_meta.json"), "w", encoding="utf-8") as f:
        json.dump(export_meta, f, indent=2, ensure_ascii=False)
    with open(os.path.join(eval_dir, "object_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"objects": meta_objects}, f, indent=2, ensure_ascii=False)

    logger.info(
        f"[semseg_export] exported {len(meta_objects)} objects to {eval_dir} "
        f"with mask_feats shape={feat_array.shape}"
    )
    return eval_dir


# ════════════════════════════════════════════════════════════════════════════
# v7_8 Chunk-isolated Frame Loop + Cross-chunk Merger
# ════════════════════════════════════════════════════════════════════════════


def select_keyframes_iggt_fps_variance(
    part_feat_chunk: np.ndarray,
    chunk_frame_indices: List[int],
    k_fps: Optional[int] = None,
    k_variance: int = VARIANCE_BOOST,
    min_keyframes: int = MIN_KEYFRAMES,
) -> List[int]:
    """
    Chunk 내부 IGGT raw part_feat 로 keyframe 선택.

    Strategy
    --------
    1. 각 frame i 에 대해 frame-level signature f_i = mean_pool(part_feat[i])
       → (D,) 벡터 (L2 normalize).
    2. chunk 첫 frame seed → 이미 뽑은 keyframe 집합 S 에 대해
       d_i = min_{j in S} (1 - cos(f_i, f_j)) 가 최대인 frame 을 다음 keyframe 으로 추가.
       k_fps 개까지 반복 (FPS in feature space).
    3. variance boost: 남은 frame 중 "직전 추가된 keyframe 대비 feature 변화량
       (1 - cos sim)" 상위 k_variance 개를 추가.

    Returns
    -------
    keyframe_global_indices : sorted List[int] — chunk_frame_indices 의 부분집합
    """
    N = len(chunk_frame_indices)
    if N == 0:
        return []

    # part_feat_chunk: (N_total_frames, H, W, D). chunk frame 만 slicing.
    f_per_frame = part_feat_chunk[chunk_frame_indices]  # (N_chunk, H, W, D)
    sig = f_per_frame.reshape(N, -1, f_per_frame.shape[-1]).mean(axis=1)  # (N, D)
    norms = np.linalg.norm(sig, axis=1, keepdims=True) + 1e-8
    sig = sig / norms

    if k_fps is None:
        k_fps = max(min_keyframes, math.ceil(N / KEYFRAMES_DENOM))
    k_fps = min(k_fps, N)

    # ── 1) FPS in feature space ──
    selected_local: List[int] = [0]                       # chunk 첫 frame seed
    min_dists = 1.0 - sig @ sig[0]                        # (N,) cosine distance
    while len(selected_local) < k_fps:
        next_idx = int(np.argmax(min_dists))
        if next_idx in selected_local:
            break
        selected_local.append(next_idx)
        new_dists = 1.0 - sig @ sig[next_idx]
        min_dists = np.minimum(min_dists, new_dists)

    # ── 2) Variance boost: 직전 keyframe 대비 변화량 큰 frame 보강 ──
    if k_variance > 0:
        # 각 frame 의 "직전 keyframe (chunk 시간순)" 대비 distance 계산.
        # selected_local 을 시간순 정렬한 뒤, 각 non-selected frame 에 대해
        # 시간상 직전 keyframe 과의 cosine distance 계산.
        sorted_kf = sorted(selected_local)
        chunk_time = np.arange(N)
        prev_kf_idx = np.zeros(N, dtype=np.int64)
        ptr = 0
        for t in range(N):
            while ptr + 1 < len(sorted_kf) and sorted_kf[ptr + 1] <= t:
                ptr += 1
            prev_kf_idx[t] = sorted_kf[ptr]
        prev_kf_feat = sig[prev_kf_idx]                          # (N, D)
        delta = 1.0 - np.einsum("nd,nd->n", sig, prev_kf_feat)   # (N,)
        # 이미 선택된 frame 은 후보 제외
        delta_mask = np.ones(N, dtype=bool)
        delta_mask[list(selected_local)] = False
        candidates = np.where(delta_mask)[0]
        if len(candidates) > 0:
            top = candidates[np.argsort(-delta[candidates])[:k_variance]]
            selected_local.extend(int(x) for x in top)

    selected_local = sorted(set(selected_local))
    keyframe_global = [chunk_frame_indices[i] for i in selected_local]
    return keyframe_global


def process_chunk_flat(
    image_paths: List[str],
    chunk_frame_indices: List[int],
    gt_world_points: np.ndarray,
    gt_depth: np.ndarray,
    unified_part_feat: np.ndarray,           # (N, H, W, D)  Procrustes-aligned
    images_rgb_list: List[Optional[np.ndarray]],   # list of length N (filled inside)
    detection_model,
    sam_predictor,
    save_dir: str,
    chunk_label: str = "chunk",
) -> Tuple[List[Dict], Dict[int, list]]:
    """
    Chunk 내부에서만 누적/매칭. `chunk_frame_indices`에 해당하는 프레임만 처리.
    chunk_local objects를 반환 (id는 globally unique uuid).

    Returns
    -------
    local_objects        : chunk 내 local 객체들
    local_mask_object_map: {frame_idx: [(mask, obj_id, conf), ...]} (chunk 프레임만)
    """
    feat_h, feat_w = unified_part_feat.shape[1:3]

    global_objects: List[Dict] = []
    mask_object_map: Dict[int, list] = {}

    # ── Keyframe 선택 (KeySG-style: keyframe 만 detection/누적 참여) ───────
    keyframe_global = select_keyframes_iggt_fps_variance(
        part_feat_chunk=unified_part_feat,
        chunk_frame_indices=chunk_frame_indices,
        k_fps=None,                # K = ceil(chunk_size / KEYFRAMES_DENOM)
        k_variance=VARIANCE_BOOST,
        min_keyframes=MIN_KEYFRAMES,
    )
    N_chunk = len(keyframe_global)
    logger.info(
        f"[v7_8-kf] {chunk_label}: frames "
        f"{chunk_frame_indices[0]}..{chunk_frame_indices[-1]} ({len(chunk_frame_indices)} total) "
        f"→ {N_chunk} keyframes: {keyframe_global}"
    )
    yolo_conf = cfg.YOLO_CONF if KEYFRAME_YOLO_CONF is None else KEYFRAME_YOLO_CONF

    # Background 제외 ON 이면 LLMDet 단계에서도 wall/floor/ceiling 검출을 drop
    # (VLM 프롬프트 차단이 1차, 이 문자열 필터가 2차 안전망).
    skip_bg_classes = list(cfg.SKIP_BG_CLASSES)
    if getattr(cfg, "VLM_EXCLUDE_BACKGROUND", False):
        skip_bg_classes = list(dict.fromkeys(
            skip_bg_classes + list(getattr(cfg, "VLM_BACKGROUND_LABELS",
                                           ("wall", "floor", "ceiling")))
        ))

    for local_step, global_idx in tqdm(
        enumerate(keyframe_global), total=N_chunk, desc=f"v7_8-kf {chunk_label}",
    ):
        # 1. Detection (keyframe only) — (RAM++) + LLMDet + SAM2
        dets_raw = detect_frame_llmdet(
            image_path=image_paths[global_idx],
            handles=detection_model,           # init_llmdet_sam2() 반환 dict
            target_h=feat_h,
            target_w=feat_w,
            classes=cfg.CLASSES,
            yolo_conf=yolo_conf,
            mask_area_threshold=cfg.MASK_AREA_THRESHOLD,
            max_bbox_area_ratio=cfg.MAX_BBOX_AREA_RATIO,
            skip_bg_classes=skip_bg_classes,
            mask_conf_threshold=cfg.MASK_CONF_THRESHOLD,
            ram_max_tags=getattr(cfg, "RAM_MAX_TAGS", 50),
        )

        # Dynamic 모드 (RAM++ or VLM) 면 class_ids 는 -1 sentinel → 글로벌 tag pool 로 remap.
        # 정적 모드면 이미 cfg.CLASSES 인덱스 → _TAG_POOL 도 cfg.CLASSES 로 시작이라 동일.
        _dynamic_tag = (
            detection_model.get("use_ram_tagging", False)
            or detection_model.get("use_vlm_tagging", False)
        )
        if _dynamic_tag and len(dets_raw["class_names"]) > 0:
            new_ids = np.array(
                [_register_tag(n) for n in dets_raw["class_names"]], dtype=int
            )
            dets_raw["class_ids"] = new_ids

        # RGB for this frame (load once from raw image — cheaper than re-running model)
        if images_rgb_list[global_idx] is None:
            img = cv2.imread(image_paths[global_idx])
            img = cv2.resize(img, (feat_w, feat_h), interpolation=cv2.INTER_AREA)
            images_rgb_list[global_idx] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frame_rgb = images_rgb_list[global_idx]

        # raw mask 시각화
        if len(dets_raw["raw_masks"]) > 0:
            save_frame_raw_masks(
                image_rgb=frame_rgb,
                masks=dets_raw["raw_masks"],
                frame_idx=global_idx,
                save_dir=os.path.join(save_dir, "RawMask"),
            )

        if len(dets_raw["masks"]) == 0:
            continue
        dets_raw["masks"] = mask_subtract_contained(dets_raw["masks"])

        # 2. Per-mask processing — pool from UNIFIED part_feat
        frame_part_feat_hw = unified_part_feat[global_idx]            # (H, W, D)
        frame_detections: List[Dict] = []
        frame_det_masks: List[np.ndarray] = []
        vis_masks, vis_fts = [], []

        for mask_idx in range(len(dets_raw["masks"])):
            mask = dets_raw["masks"][mask_idx]

            # A+B 정제 pooling (erosion + outlier 제거) — 인접 객체 feature bleed 제거.
            # 이 스크립트 전용. 다른 변형은 기존 pool_features 그대로.
            iggt_ft = pool_features_ab(frame_part_feat_hw, mask)
            if iggt_ft is None:
                continue
            vis_masks.append(mask)
            vis_fts.append(iggt_ft)

            pcd = create_masked_pcd(
                world_points=gt_world_points[global_idx],
                depth=gt_depth[global_idx],
                mask=mask,
                image_rgb=frame_rgb,
            )
            if pcd is None or len(pcd.points) < cfg.MIN_POINTS_THRESHOLD:
                continue

            # v7_8: detection 생성 단계에서도 기존처럼 DBSCAN denoise를 적용한다.
            det = create_detection(
                pcd=pcd,
                iggt_ft=iggt_ft,
                class_name=dets_raw["class_names"][mask_idx],
                class_id=int(dets_raw["class_ids"][mask_idx]),
                confidence=float(dets_raw["confidences"][mask_idx]),
                frame_idx=global_idx,
                voxel_size=cfg.DOWNSAMPLE_VOXEL_SIZE,
                dbscan_remove_noise=cfg.DBSCAN_REMOVE_NOISE,
                dbscan_eps=_dbscan_eps_arg(),
                dbscan_min_points=cfg.DBSCAN_MIN_POINTS,
            )
            if det is None:
                continue
            det["pcd"] = _cap_points(det["pcd"], cfg.OBJ_PCD_MAX_POINTS)
            det["n_points"] = len(det["pcd"].points)
            if det["n_points"] < cfg.MIN_POINTS_THRESHOLD:
                continue
            det["_mask_entries"] = [
                (global_idx, mask.copy(), float(dets_raw["confidences"][mask_idx]))
            ]
            frame_detections.append(det)
            frame_det_masks.append(mask)

        if vis_masks:
            save_frame_mask_vis(
                image_rgb=frame_rgb,
                masks=vis_masks,
                iggt_fts=vis_fts,
                frame_idx=global_idx,
                save_dir=os.path.join(save_dir, "dbmasks"),
            )

        if not frame_detections:
            continue

        # 3. Matching against GLOBAL objects (no chunk distinction)
        if len(global_objects) == 0:
            global_objects.extend(frame_detections)
            entries = []
            for di, det in enumerate(frame_detections):
                entries.append((frame_det_masks[di], det["id"], det["conf"][0]))
            mask_object_map[global_idx] = entries
            continue

        # KeySG-style within-chunk matching: IoU/IoMin gate + FAISS NN overlap
        # + IGGT visual_sim AND (chunk 내부 reference 일관 활용).
        match_indices = match_detections_to_objects(
            detections=frame_detections,
            objects=global_objects,
            iou_prefilter=cfg.V7_8_KEYSG_IOU_PREFILTER,
            radius=cfg.V7_8_KEYSG_OVERLAP_RADIUS,
            sim_thresh=cfg.V7_8_KEYSG_SIM_THRESH,
            visual_thresh=cfg.V7_8_KEYSG_VISUAL_THRESH,
        )

        entries = []
        for di, match_obj_idx in enumerate(match_indices):
            if match_obj_idx is None:
                global_objects.append(frame_detections[di])
                obj_id = frame_detections[di]["id"]
            else:
                global_objects[match_obj_idx].setdefault("_mask_entries", []).extend(
                    frame_detections[di].get("_mask_entries", [])
                )
                # concept-graphs 식 association merge: DBSCAN skip (voxel only)
                global_objects[match_obj_idx] = merge_into(
                    obj=global_objects[match_obj_idx],
                    det=frame_detections[di],
                    voxel_size=cfg.DOWNSAMPLE_VOXEL_SIZE,
                    dbscan_remove_noise=ASSOC_MERGE_DBSCAN,
                    dbscan_eps=_dbscan_eps_arg(),
                    dbscan_min_points=cfg.DBSCAN_MIN_POINTS,
                    classes=_TAG_POOL,
                    max_points=cfg.OBJ_PCD_MAX_POINTS,
                    cap_on_merge=False,
                )
                obj_id = global_objects[match_obj_idx]["id"]
            entries.append((frame_det_masks[di], obj_id, frame_detections[di]["conf"][0]))
        mask_object_map[global_idx] = entries

        # 4. Periodic post-process (chunk-internal: is_final = chunk's last frame)
        is_final = (local_step == N_chunk - 1)

        if cfg.DENOISE_INTERVAL > 0 and (
            global_idx % cfg.DENOISE_INTERVAL == 0 or is_final
        ):
            for obj in global_objects:
                if obj["n_points"] <= 1:
                    continue
                pcd_denoised = process_pcd(
                    pcd=obj["pcd"],
                    voxel_size=cfg.DOWNSAMPLE_VOXEL_SIZE,
                    dbscan_remove_noise=cfg.DBSCAN_REMOVE_NOISE,
                    dbscan_eps=_dbscan_eps_arg(),
                    dbscan_min_points=cfg.DBSCAN_MIN_POINTS,
                )
                if pcd_denoised is not None and len(pcd_denoised.points) >= 4:
                    obj["pcd"] = pcd_denoised
                    obj["n_points"] = len(pcd_denoised.points)
                    obj["bbox"] = pcd_denoised.get_axis_aligned_bounding_box()

        if cfg.FILTER_INTERVAL > 0 and (
            global_idx % cfg.FILTER_INTERVAL == 0 or is_final
        ):
            global_objects = filter_objects(
                global_objects,
                min_points=cfg.OBJ_MIN_POINTS,
                min_detections=cfg.OBJ_MIN_DETECTIONS,
            )

        if cfg.MERGE_INTERVAL > 0 and (
            global_idx % cfg.MERGE_INTERVAL == 0 or is_final
        ):
            # KeySG-style chunk-local dedup: IoU/IoMin + FAISS + IGGT visual_sim
            global_objects, dup_id_mapping = merge_duplicate_objects(
                global_objects,
                iou_prefilter=cfg.V7_8_KEYSG_DUP_IOU_PREFILTER,
                radius=cfg.V7_8_KEYSG_DUP_OVERLAP_RADIUS,
                sim_thresh=cfg.V7_8_KEYSG_DUP_SIM_THRESH,
                visual_thresh=cfg.V7_8_KEYSG_DUP_VISUAL_THRESH,
                merge_fn=merge_into,
                voxel_size=cfg.DOWNSAMPLE_VOXEL_SIZE,
                dbscan_remove_noise=cfg.DBSCAN_REMOVE_NOISE,
                dbscan_eps=_dbscan_eps_arg(),
                dbscan_min_points=cfg.DBSCAN_MIN_POINTS,
                classes=_TAG_POOL,
                cap_on_merge=False,
            )
            _update_mask_object_map(mask_object_map, dup_id_mapping)

    logger.info(f"[v7_8] {chunk_label} done: {len(global_objects)} local objects")
    return global_objects, mask_object_map


# ────────────────────────────────────────────────────────────────────────────
# Cross-chunk merge helpers
# ────────────────────────────────────────────────────────────────────────────

def _aabb_minmax(obj: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """obj['bbox']에서 (min_bound, max_bound) 추출. bbox 없으면 pcd로 재계산."""
    bbox = obj.get("bbox")
    if bbox is None:
        bbox = obj["pcd"].get_axis_aligned_bounding_box()
    return np.asarray(bbox.min_bound), np.asarray(bbox.max_bound)


def _aabb_overlap(amin, amax, bmin, bmax) -> bool:
    """AABB 교차 여부 (한 점이라도 겹치면 True)."""
    return bool(np.all(amin <= bmax) and np.all(bmin <= amax))


def _bbox_gap_from_minmax(amin, amax, bmin, bmax) -> float:
    """AABB 간 최단 gap. 겹치거나 닿으면 0."""
    gap = np.maximum(0.0, np.maximum(bmin - amax, amin - bmax))
    return float(np.linalg.norm(gap))


def _pairwise_spatial_overlap(
    obj_a: Dict, obj_b: Dict, overlap_dist_thresh: float,
) -> float:
    """
    양방향 max overlap. [0, 1].
    a→b: a 점 중 b 의 nearest 가 overlap_dist_thresh 이내인 비율 (분모 len(pts_a))
    b→a: b 점 중 a 의 nearest 가 overlap_dist_thresh 이내인 비율 (분모 len(pts_b))
    둘 중 큰 값을 반환 — 한쪽 점군이 작아도 페널티 안 받음.
    """
    pts_a = np.asarray(obj_a["pcd"].points)
    pts_b = np.asarray(obj_b["pcd"].points)
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0.0
    tree_a = cKDTree(pts_a)
    tree_b = cKDTree(pts_b)
    d_a2b, _ = tree_b.query(pts_a)
    d_b2a, _ = tree_a.query(pts_b)
    ov_ab = float((d_a2b < overlap_dist_thresh).sum() / len(pts_a))
    ov_ba = float((d_b2a < overlap_dist_thresh).sum() / len(pts_b))
    return max(ov_ab, ov_ba)


def _build_cross_chunk_edges(
    all_locals: List[Dict],
    overlap_dist_thresh: float,
    visual_thresh: float,
    spatial_thresh: float,
    bbox_gap_margin: float,
) -> List[Tuple[int, int]]:
    """
    Pairwise edge 생성. bbox gap prefilter → (spatial AND visual) AND gate.

    only_spatialoverlap 변종 — semantic class_sim 조건 미사용 (롤백).
    visual_thresh = -1.0 으로 두면 사실상 spatial only.

    Returns: list of (i, j) edges (i < j) into all_locals.
    """
    n = len(all_locals)
    if n <= 1:
        return []
    aabbs = [_aabb_minmax(o) for o in all_locals]
    edges: List[Tuple[int, int]] = []
    n_bbox_gap_pass = 0
    n_spatial_pass = 0
    n_visual_pass = 0
    for i in range(n):
        amin_i, amax_i = aabbs[i]
        for j in range(i + 1, n):
            amin_j, amax_j = aabbs[j]
            if _bbox_gap_from_minmax(
                amin_i, amax_i, amin_j, amax_j,
            ) > bbox_gap_margin:
                continue
            n_bbox_gap_pass += 1
            spatial = _pairwise_spatial_overlap(
                all_locals[i], all_locals[j], overlap_dist_thresh,
            )
            if spatial < spatial_thresh:
                continue
            n_spatial_pass += 1
            visual = float(F.cosine_similarity(
                all_locals[i]["iggt_ft"].unsqueeze(0),
                all_locals[j]["iggt_ft"].unsqueeze(0),
            ).item())
            if visual < visual_thresh:
                continue
            n_visual_pass += 1
            edges.append((i, j))
    logger.info(
        f"[v7_8_only_spatial] graph edges: {n} nodes, "
        f"bbox-gap-pass={n_bbox_gap_pass}, spatial-pass={n_spatial_pass}, "
        f"visual-pass={n_visual_pass}, final-edges={len(edges)}"
    )
    return edges


def _connected_components(
    n: int, edges: List[Tuple[int, int]],
) -> List[List[int]]:
    """Union-Find로 connected component 군집화."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for i, j in edges:
        union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)
    return list(groups.values())


def _multiway_merge_group(
    group_objs: List[Dict],
    voxel_size: float,
) -> Dict:
    """
    그룹의 모든 local 객체를 하나로 병합. 첫 객체를 base로 sequential reduce.
    iggt_ft는 각 단계에서 num_detections 가중평균 → L2 normalize.
    """
    if len(group_objs) == 1:
        return group_objs[0]
    base = group_objs[0]
    for det in group_objs[1:]:
        base.setdefault("_mask_entries", []).extend(
            det.get("_mask_entries", [])
        )
        base = merge_into(
            obj=base,
            det=det,
            voxel_size=voxel_size,
            dbscan_remove_noise=ASSOC_MERGE_DBSCAN,
            dbscan_eps=_dbscan_eps_arg(),
            dbscan_min_points=cfg.DBSCAN_MIN_POINTS,
            classes=_TAG_POOL,
            max_points=cfg.OBJ_PCD_MAX_POINTS,
            cap_on_merge=False,
        )
    return base


def _remap_mask_map_ids(
    mask_object_map: Dict[int, list],
    id_remap: Dict[str, str],
) -> None:
    """Local mask_object_map의 obj_id를 (matched된 경우) accumulator id로 치환. In-place."""
    if not id_remap:
        return
    for fidx, entries in mask_object_map.items():
        mask_object_map[fidx] = [
            (m, id_remap.get(oid, oid), c) for (m, oid, c) in entries
        ]


def process_all_frames_chunked(
    image_paths: List[str],
    gt_world_points: np.ndarray,
    gt_depth: np.ndarray,
    unified_part_feat: np.ndarray,
    images_rgb_list: List[Optional[np.ndarray]],
    detection_model,
    sam_predictor,
    save_dir: str,
    chunk_size: int,
) -> Tuple[List[Dict], Dict[int, list]]:
    """
    각 chunk에서 local 객체 추출 → 모든 chunk 끝나고 한 번에 N-to-M graph merge.

    1. 각 chunk: process_chunk_flat → local_objects (chunk 내부 dedup 완료)
    2. 모든 chunk의 local을 하나의 풀에 모음
    3. AABB prefilter → (spatial AND visual) AND gate → edge 생성
    4. Connected components → 한 그룹 = 한 global object (multi-way merge)
    """
    N = len(image_paths)
    if chunk_size <= 0:
        chunk_size = N
    chunks = [
        list(range(i, min(i + chunk_size, N))) for i in range(0, N, chunk_size)
    ]
    logger.info(
        f"[v7_8] split {N} frames → {len(chunks)} chunks "
        f"(size={chunk_size}, last={len(chunks[-1])})"
    )

    # ── Step 1: 모든 chunk 처리 → local objects 풀에 모음 ────────────────
    all_locals: List[Dict] = []
    chunk_mask_maps: List[Dict[int, list]] = []
    for chunk_idx, chunk_frames in enumerate(chunks):
        chunk_label = f"chunk{chunk_idx+1}/{len(chunks)}"
        local_objects, local_mask_map = process_chunk_flat(
            image_paths=image_paths,
            chunk_frame_indices=chunk_frames,
            gt_world_points=gt_world_points,
            gt_depth=gt_depth,
            unified_part_feat=unified_part_feat,
            images_rgb_list=images_rgb_list,
            detection_model=detection_model,
            sam_predictor=sam_predictor,
            save_dir=save_dir,
            chunk_label=chunk_label,
        )
        all_locals.extend(local_objects)
        chunk_mask_maps.append(local_mask_map)
    logger.info(
        f"[v7_8] all chunks done — collected {len(all_locals)} local objects total"
    )

    # ── Step 2: graph 구축 (bbox prefilter → spatial AND visual) ────────
    # only_spatialoverlap: visual_thresh = -1.0 (config) → 사실상 spatial only
    edges = _build_cross_chunk_edges(
        all_locals=all_locals,
        overlap_dist_thresh=cfg.V7_8_CROSS_EDGE_OVERLAP_DIST,
        visual_thresh=cfg.V7_8_CROSS_EDGE_VISUAL_THRESH,
        spatial_thresh=cfg.V7_8_CROSS_EDGE_SPATIAL_THRESH,
        bbox_gap_margin=cfg.V7_8_CROSS_EDGE_BBOX_GAP_MARGIN,
    )

    # ── Step 3: Connected components ────────────────────────────────────
    groups = _connected_components(len(all_locals), edges)
    group_size_counter: Dict[int, int] = {}
    for g in groups:
        group_size_counter[len(g)] = group_size_counter.get(len(g), 0) + 1
    logger.info(
        f"[v7_8] CC: {len(groups)} groups from {len(all_locals)} nodes "
        f"(size dist: {dict(sorted(group_size_counter.items()))})"
    )

    # ── Step 4: 그룹별 multi-way merge ──────────────────────────────────
    global_objects: List[Dict] = []
    id_remap: Dict[str, str] = {}
    for group_indices in groups:
        group_objs = [all_locals[i] for i in group_indices]
        merged = _multiway_merge_group(
            group_objs=group_objs,
            voxel_size=cfg.DOWNSAMPLE_VOXEL_SIZE,
        )
        global_objects.append(merged)
        # 그룹 멤버 모두 → merged.id 로 remap
        merged_id = merged["id"]
        for li in group_indices:
            old_id = all_locals[li]["id"]
            if old_id != merged_id:
                id_remap[old_id] = merged_id

    # ── Step 5: 모든 chunk의 mask map 합치고 id 보정 ────────────────────
    all_mask_object_map: Dict[int, list] = {}
    for local_mask_map in chunk_mask_maps:
        _remap_mask_map_ids(local_mask_map, id_remap)
        all_mask_object_map.update(local_mask_map)

    accumulator = global_objects
    logger.info(
        f"[v7_8] chunked pipeline done: {len(accumulator)} global objects "
        f"across {len(chunks)} chunks"
    )
    return accumulator, all_mask_object_map


# ════════════════════════════════════════════════════════════════════════════
# Pipeline entry
# ════════════════════════════════════════════════════════════════════════════

def _resolve_dataset_and_paths(
    dataset: Optional[str],
    use_replica: Optional[bool],
    target_dir: str,
    save_dir: Optional[str],
) -> Tuple[str, Optional[Dict], str, str]:
    """
    Save dir / scene_name resolution priority (high → low):
      1. Explicit `save_dir` argument         → 그대로, scene_name=basename(save_dir)
      2. cfg.SAVE_DIR (shell sed 또는 config) → save_dir = cfg.SAVE_DIR, scene_name=basename
      3. Fallback (cfg.SAVE_DIR도 없을 때)    → dataset spec의 save_root + spec.scene_id

    핵심: 어떤 경로에서도 추가 suffix 안 붙음. cfg.SAVE_DIR가 그대로 최종 경로.
    """
    if dataset is None and use_replica:
        dataset = "replica"
    if dataset is None:
        dataset = getattr(cfg, "DATASET_TYPE", "demo")

    # 1. resolved_save 결정
    if save_dir is not None:
        resolved_save = save_dir
    elif getattr(cfg, "SAVE_DIR", ""):
        resolved_save = cfg.SAVE_DIR
    else:
        # cfg.SAVE_DIR도 없는 경우 (이론상 거의 없음): spec save_root 폴백
        if dataset in cfg.DATASETS:
            spec_tmp = cfg.DATASETS[dataset]
            save_root = spec_tmp.get("save_root", f"./{dataset}_out")
            resolved_save = os.path.join(save_root, spec_tmp["scene_id"])
        else:
            resolved_save = f"./{dataset}_out"

    # 2. scene_name 도출 = basename(resolved_save)
    scene_name = os.path.basename(resolved_save.rstrip("/"))
    if dataset == "demo" and target_dir:
        # demo 모드는 target_dir 기준 scene_name (역호환)
        scene_name = os.path.basename(target_dir.rstrip("/"))

    # 3. dataset spec — scene_id를 derived scene_name으로 override
    if dataset == "demo":
        return dataset, None, resolved_save, scene_name
    if dataset not in cfg.DATASETS:
        raise ValueError(
            f"Unknown dataset '{dataset}'. "
            f"Available: {list(cfg.DATASETS.keys()) + ['demo']}"
        )
    spec = dict(cfg.DATASETS[dataset])     # shallow copy (원본 안 건드림)
    # Multi-scene datasets (replica/replica_v2): scene_id follows the save_dir
    # basename so one config drives many scenes. Single-scene datasets
    # (e.g. ai2thor/FloorPlan) keep the scene_id declared in the config, so the
    # output folder name no longer dictates which scene is loaded.
    if spec.get("multi_scene", True):
        spec["scene_id"] = scene_name
    return dataset, spec, resolved_save, scene_name


def run_pipeline(
    model_path: str = cfg.MODEL_PATH,
    target_dir: str = cfg.TARGET_DIR,
    save_dir: Optional[str] = None,
    dataset: Optional[str] = None,
    use_replica: Optional[bool] = None,
) -> List[Dict]:

    dataset, dataset_spec, save_dir, scene_name = _resolve_dataset_and_paths(
        dataset=dataset, use_replica=use_replica,
        target_dir=target_dir, save_dir=save_dir,
    )
    os.makedirs(save_dir, exist_ok=True)

    # Per-dataset 입력 해상도 적용 (aspect ratio 보존). cfg.IMAGE_SIZE 를 in-place
    # 로 갱신하므로 이후 모든 cfg.IMAGE_SIZE 참조(loader resize, IGGT/LLMDet/SAM2
    # forward, object-mask canvas)가 동일 값을 사용한다. spec 에 image_size 가
    # 없으면 config 의 전역 IMAGE_SIZE 를 그대로 둔다.
    if dataset_spec is not None and dataset_spec.get("image_size"):
        cfg.IMAGE_SIZE = tuple(dataset_spec["image_size"])

    logger.info(f"[v7_7] Dataset: {dataset}  scene: {scene_name}  "
                f"image_size: {tuple(cfg.IMAGE_SIZE)}  save_dir: {save_dir}")
    timings: Dict[str, float] = {}

    # RAM++ free-form tag → global int idx mapping (run 단위 초기화)
    _reset_tag_pool()

    # ─── Phase 1: Data load ──────────────────────────────────────────────
    t = time.time()
    if dataset_spec is None:
        gt_data = load_gt_data(target_dir)
    elif dataset == "replica_v2":
        gt_data = load_replica_v2_data(dataset_spec, label=dataset)
    else:
        gt_data = load_sequence_data(dataset_spec, label=dataset)
    gt_world_points = gt_data["gt_world_points"]
    gt_depth = gt_data["gt_depth"]
    gt_extrinsic = gt_data["gt_extrinsic"]
    image_paths = gt_data["image_paths"]
    intrinsic = gt_data["intrinsic"]
    depth_paths = gt_data.get("depth_paths")
    traj_path_for_export = gt_data.get("traj_path")
    stride_for_export = int(gt_data.get("stride", 1))
    total_frames = len(image_paths)
    timings["01_gt_load"] = time.time() - t
    logger.info(f"GT loaded: {total_frames} frames [{timings['01_gt_load']:.2f}s]")

    # ─── Phase 2/3: Anchor + Chunked Procrustes-aligned IGGT inference ──
    t = time.time()
    iggt_model = load_iggt_model(model_path)
    timings["02_model_load"] = time.time() - t

    # Reconstruct full 4x4 c2w poses from gt_extrinsic (3x4)  + identity bottom row
    poses_c2w_full = np.zeros((total_frames, 4, 4), dtype=np.float32)
    poses_c2w_full[:, :3, :] = gt_extrinsic
    poses_c2w_full[:, 3, 3] = 1.0

    t = time.time()
    # ─── Phase 3 (v7_8_spatialoverlap): alignment 없는 chunk 별 독립 IGGT ──
    # CHUNK_SIZE = V7_8_CHUNK_SIZE = 50 (matching loop 와 동일 boundary)
    # 각 chunk segment 가 자기 reference space → cross-chunk visual sim 의미 없음
    # → cross-chunk merge 는 spatial overlap 만 사용 (V7_8_CROSS_EDGE_VISUAL_THRESH=-1.0)
    unified_part_feat, align_diag = compute_chunked_part_feat_unaligned(
        model=iggt_model,
        rgb_paths=image_paths,
        chunk_size=cfg.V7_8_CHUNK_SIZE,
        image_size=cfg.IMAGE_SIZE,
        device=DEVICE,
        return_diagnostics=True,
    )
    timings["03_iggt_align"] = time.time() - t
    logger.info(f"Unified part_feat (chunked unaligned): {unified_part_feat.shape}  "
                f"method={align_diag.get('method')}, "
                f"num_chunks={align_diag['num_chunks']}, "
                f"chunk_sizes={align_diag['chunk_sizes']}")

    # save alignment diagnostics
    align_diag_dir = os.path.join(save_dir, "alignment_diagnostics")
    os.makedirs(align_diag_dir, exist_ok=True)
    with open(os.path.join(align_diag_dir, "alignment_diag.json"), "w") as f:
        diag_payload = dict(align_diag)
        # tuple 등 non-JSON 자료형 정규화
        if "chunk_ranges" in diag_payload:
            diag_payload["chunk_ranges"] = [list(r) for r in diag_payload["chunk_ranges"]]
        json.dump(diag_payload, f, indent=2, default=str)

    # release IGGT
    del iggt_model
    gc.collect()
    torch.cuda.empty_cache()

    # ─── Phase 4: Detection model init (Tagging + LLMDet + SAM2) ──────────
    # TAGGING_MODE = "static" | "ram" | "vlm" 토글로 백엔드 선택.
    t = time.time()
    _tagging_mode = str(getattr(cfg, "TAGGING_MODE", "ram")).lower().strip()
    det_handles = init_llmdet_sam2(
        llmdet_model_id="iSEE-Laboratory/llmdet_large",
        sam2_config="configs/sam2.1/sam2.1_hiera_l.yaml",
        sam2_ckpt=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "checkpoint", "sam2.1_hiera_large.pt",
        ),
        device=DEVICE,
        use_ram_tagging=(_tagging_mode == "ram"),
        ram_plus_ckpt=getattr(cfg, "RAM_PLUS_CKPT", None),
        ram_image_size=getattr(cfg, "RAM_IMAGE_SIZE", 384),
        use_vlm_tagging=(_tagging_mode == "vlm"),
        vlm_provider=getattr(cfg, "VLM_PROVIDER", "openai"),
        vlm_model=getattr(cfg, "VLM_MODEL", "gpt-5-mini"),
        vlm_max_tags=getattr(cfg, "VLM_MAX_TAGS", 50),
        vlm_exclude_background=getattr(cfg, "VLM_EXCLUDE_BACKGROUND", False),
        vlm_background_labels=tuple(getattr(cfg, "VLM_BACKGROUND_LABELS",
                                            ("wall", "floor", "ceiling"))),
    )
    logger.info(f"[Tagging] mode={_tagging_mode}")
    # 기존 코드 호환: detection_model / sam_predictor 자리에 동일 핸들 전달
    detection_model = det_handles
    sam_predictor = det_handles
    timings["04_det_init"] = time.time() - t

    # ─── Phase 5: Chunk-isolated frame loop + cross-chunk merge ─────────
    # only_spatialoverlap: cross-chunk merge 는 spatial only (class_sim 미사용).
    #   bbox_gap < 0.05 AND spatial > V7_8_CROSS_EDGE_SPATIAL_THRESH (0.6) AND
    #   visual > V7_8_CROSS_EDGE_VISUAL_THRESH (-1.0; 비활성)
    t = time.time()
    images_rgb_list: List[Optional[np.ndarray]] = [None] * total_frames
    global_objects, all_mask_object_map = process_all_frames_chunked(
        image_paths=image_paths,
        gt_world_points=gt_world_points,
        gt_depth=gt_depth,
        unified_part_feat=unified_part_feat,
        images_rgb_list=images_rgb_list,
        detection_model=detection_model,
        sam_predictor=sam_predictor,
        save_dir=save_dir,
        chunk_size=cfg.V7_8_CHUNK_SIZE,
    )
    timings["05_chunked_loop"] = time.time() - t
    logger.info(f"Chunked loop done: {len(global_objects)} global objects "
                f"[{timings['05_chunked_loop']:.2f}s]")

    # ─── Phase 6: class similarity matrix (Alpha-CLIP text encoder) ─────
    # Phase 7 final merge 에서만 사용 (cross-chunk merge 에서는 미사용).
    t = time.time()
    aclip_model_tmp, _, _ = init_alpha_clip_model(ALPHA_CLIP_CKPT, DEVICE)
    class_sim_matrix, class_to_idx = compute_class_sim_matrix(
        cfg.CLASSES, aclip_model_tmp, DEVICE,
    )
    del aclip_model_tmp
    gc.collect()
    torch.cuda.empty_cache()
    timings["06_class_sim"] = time.time() - t

    # ─── Phase 7: final overlap + class merge (v7_5와 동일) ─────────────
    t = time.time()
    global_objects = filter_objects(
        global_objects, min_points=cfg.OBJ_MIN_POINTS, min_detections=cfg.OBJ_MIN_DETECTIONS,
    )
    N = len(global_objects)
    final_dup_mapping = {}
    if N > 1:
        overlap_mat = np.zeros((N, N))
        for i in range(N):
            for j in range(i + 1, N):
                amin_i, amax_i = _aabb_minmax(global_objects[i])
                amin_j, amax_j = _aabb_minmax(global_objects[j])
                if _bbox_gap_from_minmax(
                    amin_i, amax_i, amin_j, amax_j,
                ) > cfg.V7_8_FINAL_MERGE_BBOX_GAP_MARGIN:
                    continue
                ov_ij = _compute_overlap_pcd(global_objects[i]["pcd"],
                                              global_objects[j]["pcd"],
                                              cfg.V7_8_FINAL_MERGE_OVERLAP_DIST)
                ov_ji = _compute_overlap_pcd(global_objects[j]["pcd"],
                                              global_objects[i]["pcd"],
                                              cfg.V7_8_FINAL_MERGE_OVERLAP_DIST)
                overlap_mat[i, j] = max(ov_ij, ov_ji)
                overlap_mat[j, i] = overlap_mat[i, j]
        merged_flags = [False] * N
        for i in range(N):
            if merged_flags[i]: continue
            for j in range(i + 1, N):
                if merged_flags[j]: continue
                if overlap_mat[i, j] >= cfg.V7_8_FINAL_MERGE_OVERLAP_THRESH:
                    name_i = global_objects[i].get("class_name", "")
                    name_j = global_objects[j].get("class_name", "")
                    class_ok = False
                    if name_i == name_j:
                        class_ok = True
                    elif name_i in class_to_idx and name_j in class_to_idx:
                        if class_sim_matrix[class_to_idx[name_i], class_to_idx[name_j]] >= cfg.V7_8_FINAL_MERGE_CLASS_SIM_THRESH:
                            class_ok = True
                    elif name_i == "none" or name_j == "none":
                        class_ok = True
                    if not class_ok: continue
                    absorbed_id = global_objects[j]["id"]
                    surviving_id = global_objects[i]["id"]
                    saved_iggt = global_objects[i]["iggt_ft"].clone()
                    global_objects[i] = merge_into(
                        global_objects[i], global_objects[j],
                        cfg.DOWNSAMPLE_VOXEL_SIZE, cfg.DBSCAN_REMOVE_NOISE,
                        _dbscan_eps_arg(), cfg.DBSCAN_MIN_POINTS,
                        _TAG_POOL, cap_on_merge=False,
                    )
                    global_objects[i]["iggt_ft"] = saved_iggt
                    global_objects[i].setdefault("_mask_entries", []).extend(
                        global_objects[j].get("_mask_entries", [])
                    )
                    merged_flags[j] = True
                    final_dup_mapping[absorbed_id] = surviving_id
        before = N
        global_objects = [obj for obj, m in zip(global_objects, merged_flags) if not m]
        removed = before - len(global_objects)
        if removed > 0:
            logger.info(f"Final overlap+class merge: {before} → {len(global_objects)}")

    _update_mask_object_map(all_mask_object_map, final_dup_mapping)
    timings["07_postprocess"] = time.time() - t
    logger.info(f"After post-process: {len(global_objects)} objects")

    # ─── Phase 8: top-K + open_clip ViT-H-14 feat + label (DGSG-style crop) ──
    # 변경점 (vs Alpha-CLIP 경로):
    #   - 모델: Alpha-CLIP ViT-L/14(768d) → open_clip ViT-H-14, laion2b_s32b_b79k(1024d)
    #   - Crop: mask + alpha 채널 → mask tight bbox + 20px padding 단일 RGB crop
    #     (Dynamic-GSG `compute_clip_features_batched` 와 동일한 방식, 배경 포함)
    #   - 집계: top-K feature 단순 평균 → L2 normalize
    #   - 라벨링: open_clip ViT-H-14 text encoder 로 교체 (dim 일치)
    t = time.time()
    del detection_model, sam_predictor
    gc.collect()
    torch.cuda.empty_cache()

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        "ViT-H-14", "laion2b_s32b_b79k",
    )
    clip_model = clip_model.to(DEVICE).eval()
    clip_tokenizer = open_clip.get_tokenizer("ViT-H-14")
    logger.info("open_clip ViT-H-14 (laion2b_s32b_b79k) loaded")

    DGSG_CROP_PADDING = 20

    surviving_ids = {obj["id"] for obj in global_objects}
    obj_to_masks = invert_mask_object_map(all_mask_object_map, surviving_ids)

    # 각 객체의 top-1 키프레임 mask crop 을 디스크에 저장 (downstream 검수용).
    # 파일명의 idx 는 enumerate(global_objects) 순서 — Phase 10 의 obj["index"]
    # 와 동일 (remove 가 일어나도 surviving idx 가 그대로 보존됨).
    top1_dir = os.path.join(save_dir, "top1_crops")
    os.makedirs(top1_dir, exist_ok=True)

    processed_clip = 0
    for i, obj in enumerate(global_objects):
        mask_list = obj_to_masks.get(obj["id"], [])
        if not mask_list:
            obj["clip_feature"] = None
            obj["clip_label_feature"] = None
            obj["clip_topk_frames"] = []
            obj["top1_crop_path"] = None
            continue
        obj_points = np.asarray(obj["pcd"].points)
        topk = select_topk_masks(
            mask_list=mask_list,
            obj_points=obj_points,
            gt_depth=gt_depth,
            gt_extrinsic=gt_extrinsic,
            intrinsic=intrinsic,
            k=cfg.CLIP_TOPK,
            coverage_weight=cfg.CLIP_COVERAGE_WEIGHT,
            vis_threshold=cfg.CLIP_VIS_THRESHOLD,
            min_bbox_size=cfg.CLIP_MIN_BBOX_SIZE,
        )
        if not topk:
            obj["clip_feature"] = None
            obj["clip_label_feature"] = None
            obj["clip_topk_frames"] = []
            obj["top1_crop_path"] = None
            continue

        # top-1 keyframe mask crop 을 디스크에 저장 (CLIP loop 의 padding/clamp 로직 재사용).
        obj["top1_crop_path"] = None
        f1, m1, _ = topk[0]
        top1_img = _load_original_image(image_paths[f1])
        H1, W1 = top1_img.shape[:2]
        m1_resized = _resize_mask_to_image(m1, H1, W1)
        if m1_resized.any():
            ys1, xs1 = np.where(m1_resized)
            x1_ = max(0, int(xs1.min()) - DGSG_CROP_PADDING)
            y1_ = max(0, int(ys1.min()) - DGSG_CROP_PADDING)
            x2_ = min(W1, int(xs1.max()) + 1 + DGSG_CROP_PADDING)
            y2_ = min(H1, int(ys1.max()) + 1 + DGSG_CROP_PADDING)
            if (x2_ - x1_) >= 5 and (y2_ - y1_) >= 5:
                fname = f"obj_{i:04d}_f{int(f1):06d}.jpg"
                fpath = os.path.join(top1_dir, fname)
                Image.fromarray(top1_img).crop((x1_, y1_, x2_, y2_)).save(fpath, quality=95)
                obj["top1_crop_path"] = os.path.join("top1_crops", fname)

        # top-K 각 keyframe → DGSG-style 단일 RGB crop (mask bbox + 20px padding)
        preprocessed = []
        for frame_idx, mask, _ in topk:
            orig_img = _load_original_image(image_paths[frame_idx])
            orig_h, orig_w = orig_img.shape[:2]
            mask_resized = _resize_mask_to_image(mask, orig_h, orig_w)
            if not mask_resized.any():
                continue
            ys, xs = np.where(mask_resized)
            x_min = int(xs.min()); x_max = int(xs.max()) + 1
            y_min = int(ys.min()); y_max = int(ys.max()) + 1
            # DGSG: padding 20px (이미지 경계 clamp)
            x_min = max(0, x_min - DGSG_CROP_PADDING)
            y_min = max(0, y_min - DGSG_CROP_PADDING)
            x_max = min(orig_w, x_max + DGSG_CROP_PADDING)
            y_max = min(orig_h, y_max + DGSG_CROP_PADDING)
            if (x_max - x_min) < 5 or (y_max - y_min) < 5:
                continue
            pil_crop = Image.fromarray(orig_img).crop((x_min, y_min, x_max, y_max))
            preprocessed.append(clip_preprocess(pil_crop))

        if preprocessed:
            batch = torch.stack(preprocessed).to(DEVICE)
            with torch.no_grad():
                feats = clip_model.encode_image(batch).float()  # (K, 1024)
                feats = F.normalize(feats, dim=-1)
            clip_feat = feats.mean(dim=0)                       # 단순 평균
            clip_feat = F.normalize(clip_feat, dim=0).cpu()
            obj["clip_feature"] = clip_feat.numpy()
            obj["clip_label_feature"] = clip_feat.numpy()
        else:
            obj["clip_feature"] = None
            obj["clip_label_feature"] = None
        obj["clip_topk_frames"] = [f for f, _, _ in topk]
        processed_clip += 1
    logger.info(f"open_clip ViT-H-14 features computed: {processed_clip} objects")

    # 라벨링: open_clip ViT-H-14 text encoder 로 cosine sim argmax
    prompts = [f"a {c} in a scene" for c in cfg.CLASSES]
    text_tokens = clip_tokenizer(prompts).to(DEVICE)
    with torch.no_grad():
        text_feats = clip_model.encode_text(text_tokens).float()
        text_feats = F.normalize(text_feats, dim=-1).cpu()      # (N_classes, 1024)
    labeled = 0
    for obj in global_objects:
        feat = obj.get("clip_feature")
        if feat is None:
            obj["clip_label"] = None
            obj["clip_confidence"] = 0.0
            continue
        sim = (torch.from_numpy(feat).unsqueeze(0) @ text_feats.T).squeeze(0)
        best = int(sim.argmax().item())
        obj["clip_label"] = cfg.CLASSES[best]
        obj["clip_confidence"] = float(sim[best])
        labeled += 1
    logger.info(f"open_clip labels assigned: {labeled} objects")

    del clip_model, clip_preprocess, clip_tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    timings["08_clip_label"] = time.time() - t

    # ─── Phase 8.5: Object representation (K-Gaussian) ──────────────────
    # 각 객체 pcd 를 K-Gaussian mixture로 적합 → obj["gaussians"] 주입.
    # 그리고 (1) 3DGS-like PLY + meta JSON, (2) 객체별 inst_color 로 색칠된
    # ellipsoid GLB 두 형태로 export.
    if getattr(cfg, "OBJ_REPR_ENABLED", True):
        t = time.time()
        try:
            from mapping.object_repr import (
                compute_object_representations,
                export_object_representations,
                export_object_repr_glb,
            )

            _obj_repr_mode = getattr(cfg, "OBJ_REPR_MODE", "gmm")
            compute_object_representations(
                global_objects,
                mode=_obj_repr_mode,
                voxel_size=getattr(cfg, "OBJ_REPR_VOXEL", 0.015),
                max_points_fit=getattr(cfg, "OBJ_REPR_MAX_POINTS_FIT", 8000),
                k_min=getattr(cfg, "OBJ_REPR_K_MIN", 4),
                k_max=getattr(cfg, "OBJ_REPR_K_MAX", 32),
                pts_per_gaussian=getattr(cfg, "OBJ_REPR_PTS_PER", 150),
                min_cluster_pts=getattr(cfg, "OBJ_REPR_MIN_CLUSTER_PTS", 12),
                reg_covar=getattr(cfg, "OBJ_REPR_REG_COVAR", 1e-6),
                samples_per_gaussian=getattr(cfg, "OBJ_REPR_SAMPLES_PER", 32),
                surface_quantile=getattr(cfg, "OBJ_REPR_SURF_Q", 0.7),
                nn_min=getattr(cfg, "OBJ_REPR_NN_MIN", 5),
                nn_radius=getattr(cfg, "OBJ_REPR_NN_RADIUS", 0.03),
                store_rgb_uint8=getattr(cfg, "OBJ_REPR_RGB_UINT8", True),
                skip_bg_class_names=tuple(
                    getattr(cfg, "OBJ_REPR_SKIP_BG_CLASSES",
                            getattr(cfg, "SKIP_BG_CLASSES", ("wall", "floor", "ceiling")))
                ),
                seed=getattr(cfg, "OBJ_REPR_SEED", 0),
                gmm_max_iter=getattr(cfg, "OBJ_REPR_GMM_MAX_ITER", 80),
            )
            export_object_representations(
                global_objects,
                os.path.join(save_dir, f"{scene_name}_object_repr"),
            )
            export_object_repr_glb(
                global_objects,
                gt_extrinsic,
                os.path.join(save_dir, f"{scene_name}_object_repr.glb"),
                n_sigma=getattr(cfg, "OBJ_REPR_GLB_N_SIGMA", 1.5),
                subdivisions=getattr(cfg, "OBJ_REPR_GLB_SUBDIV", 2),
                use_gaussian_rgb=getattr(cfg, "OBJ_REPR_GLB_USE_GAUSSIAN_RGB", False),
            )
        except Exception as e:
            logger.warning(f"[obj_repr] failed: {e}", exc_info=True)
        timings["08b_obj_repr"] = time.time() - t

    # ─── Phase 9: Export ────────────────────────────────────────────────
    t = time.time()
    export_object_glb(
        global_objects, gt_extrinsic,
        os.path.join(save_dir, f"{scene_name}_objects.glb"),
    )
    export_rgb_glb(
        global_objects, gt_extrinsic,
        os.path.join(save_dir, f"{scene_name}_rgb.glb"),
    )
    export_pcd(
        global_objects,
        os.path.join(save_dir, f"{scene_name}_objects.ply"),
        use_inst_color=True,
    )
    # Optional visualization-only export (slow on many-core CPUs).
    # Enable with OSGU_EXPORT_TSDF_MESH=1.
    if os.environ.get("OSGU_EXPORT_TSDF_MESH", "0") == "1":
        try:
            export_scene_tsdf_mesh_glb(
                objects=global_objects,
                mask_object_map=all_mask_object_map,
                image_paths=image_paths,
                images_rgb_list=images_rgb_list,
                gt_depth=gt_depth,
                gt_extrinsic=gt_extrinsic,
                intrinsic=intrinsic,
                save_path=os.path.join(save_dir, f"{scene_name}_scene_tsdf_with_objects.glb"),
                image_size=cfg.IMAGE_SIZE,
                voxel_length=float(getattr(cfg, "TSDF_MESH_VOXEL_LENGTH", 0.015)),
                sdf_trunc=float(getattr(cfg, "TSDF_MESH_SDF_TRUNC", 0.06)),
                depth_trunc=float(getattr(cfg, "TSDF_MESH_DEPTH_TRUNC", 6.0)),
            )
        except Exception as e:
            logger.warning(f"[tsdf_mesh] failed to export scene TSDF mesh: {e}", exc_info=True)

    scene_meta = {
        "coord_align": {
            "enabled": bool(cfg.ENABLE_GRAVITY_ALIGN),
            "target_up_axis": cfg.TARGET_UP_AXIS,
            "floor_to_zero": bool(cfg.FLOOR_TO_ZERO),
            "up_axis_source": gt_data.get("up_axis_source"),
            "up_axis_agreement_deg": gt_data.get("up_axis_agreement_deg"),
            "up_vector_pre": (gt_data["up_vector_pre"].tolist()
                              if gt_data.get("up_vector_pre") is not None else None),
            "R_align": gt_data["R_align"].tolist() if "R_align" in gt_data else None,
            "floor_offset": float(gt_data.get("floor_offset", 0.0)),
            "floor_z": gt_data.get("floor_z"),
            "ceiling_z": gt_data.get("ceiling_z"),
            "room_height": gt_data.get("room_height"),
            "first_pose_relative": True,
            "traj_path": gt_data.get("traj_path"),
            "first_pose_inv": (
                _invert_se3(_load_poses_c2w(gt_data["traj_path"])[0]).tolist()
                if gt_data.get("traj_path") and os.path.isfile(gt_data["traj_path"])
                else None
            ),
        },
        "v7_7_alignment": {
            "anchor_indices_global": align_diag.get("anchor_indices_global", []),
            "num_chunks":            align_diag.get("num_chunks", 0),
            # spatialoverlap 모드는 procrustes 안 함 → 빈 리스트
            "procrustes_residuals":  align_diag.get("procrustes_residuals", []),
            "K_anchor":              align_diag.get("K_anchor", 0),
            "method":                align_diag.get("method", "procrustes"),
        },
        "v7_8_thresholds": {
            "mask3d_match_visual_thresh": cfg.V7_8_MASK3D_MATCH_VISUAL_THRESH,
            "mask3d_match_spatial_thresh": cfg.V7_8_MASK3D_MATCH_SPATIAL_THRESH,
            "mask3d_match_overlap_dist": cfg.V7_8_MASK3D_MATCH_OVERLAP_DIST,
            "local_dup_visual_thresh": cfg.V7_8_LOCAL_DUP_VISUAL_THRESH,
            "local_dup_overlap_thresh": cfg.V7_8_LOCAL_DUP_OVERLAP_THRESH,
            "local_dup_overlap_dist": cfg.V7_8_LOCAL_DUP_OVERLAP_DIST,
            "local_dup_bbox_gap_margin": cfg.V7_8_LOCAL_DUP_BBOX_GAP_MARGIN,
            "cross_edge_visual_thresh": cfg.V7_8_CROSS_EDGE_VISUAL_THRESH,
            "cross_edge_spatial_thresh": cfg.V7_8_CROSS_EDGE_SPATIAL_THRESH,
            "cross_edge_overlap_dist": cfg.V7_8_CROSS_EDGE_OVERLAP_DIST,
            "cross_edge_bbox_gap_margin": cfg.V7_8_CROSS_EDGE_BBOX_GAP_MARGIN,
            "final_merge_overlap_thresh": cfg.V7_8_FINAL_MERGE_OVERLAP_THRESH,
            "final_merge_overlap_dist": cfg.V7_8_FINAL_MERGE_OVERLAP_DIST,
            "final_merge_bbox_gap_margin": cfg.V7_8_FINAL_MERGE_BBOX_GAP_MARGIN,
            "final_merge_class_sim_thresh": cfg.V7_8_FINAL_MERGE_CLASS_SIM_THRESH,
        },
    }
    export_object_nodes_with_clip(
        global_objects,
        os.path.join(save_dir, f"{scene_name}_nodes.json"),
        scene_meta=scene_meta,
    )
    save_clip_features(
        global_objects,
        os.path.join(save_dir, f"{scene_name}_clip_features.npy"),
    )
    save_keyframe_info(
        global_objects,
        os.path.join(save_dir, f"{scene_name}_keyframes.txt"),
    )

    # images_rgb 배열 조립
    images_rgb_all = np.stack([
        img if img is not None else np.zeros(
            (cfg.IMAGE_SIZE[1], cfg.IMAGE_SIZE[0], 3), dtype=np.uint8
        )
        for img in images_rgb_list
    ])
    save_object_masks(
        mask_object_map=all_mask_object_map,
        objects=global_objects,
        images_rgb=images_rgb_all,
        save_dir=os.path.join(save_dir, "object_masks"),
    )
    timings["09_export"] = time.time() - t

    # ─── Phase 10: GPT classification (v7_8 trigger + adaptive view) ────
    # 비용 절약: V7_8_SKIP_CLASSIFICATION=1 로 스킵 가능.
    t = time.time()
    eval_objects = global_objects
    phase10_completed = False
    if os.environ.get("V7_8_SKIP_CLASSIFICATION", "0") == "1":
        logger.info("[v7_8] V7_8_SKIP_CLASSIFICATION=1 → Phase 10 (GPT) 스킵")
        timings["10_classify"] = time.time() - t
    else:
        nodes_json_path = os.path.join(save_dir, f"{scene_name}_nodes.json")
        # Load raw (un-preprocessed) poses for the RGB_D_for_next export so the
        # downstream-stage traj.txt matches the original dataset convention.
        _raw_poses_for_export = None
        if traj_path_for_export and os.path.isfile(traj_path_for_export):
            try:
                _raw_poses_for_export = _load_poses_c2w(traj_path_for_export)[::stride_for_export]
                if len(_raw_poses_for_export) != len(image_paths):
                    logger.warning(
                        "[v7_8] raw pose / image count mismatch; skipping pose export"
                    )
                    _raw_poses_for_export = None
            except Exception as _e:
                logger.warning(f"[v7_8] could not load raw poses for export: {_e}")
        try:
            result = run_classification_pipeline_v7_8(
                nodes_json_path=nodes_json_path,
                image_paths=image_paths,
                obj_to_masks=obj_to_masks,
                mask_object_map=all_mask_object_map,
                objects=global_objects,
                save_dir=save_dir,
                depth_paths=depth_paths,
                poses_c2w=_raw_poses_for_export,
            )
            surviving = set(result.get("surviving_indices", []))
            final_objects = []
            for i, o in enumerate(global_objects):
                if i in surviving:
                    o["index"] = i
                    final_objects.append(o)
            sem_edges = result.get("semantic_edges", []) or []
            if sem_edges:
                rel_edges = [
                    (int(e["source"]), int(e["target"]),
                     str(e.get("relation", "on")))
                    for e in sem_edges
                ]
            else:
                rel_edges = [
                    (int(e["static_idx"]), int(e["dynamic_idx"]))
                    for e in result.get("rough_relation_edges", [])
                ]
            if final_objects:
                export_object_glb(
                    final_objects, gt_extrinsic,
                    os.path.join(save_dir, f"{scene_name}_objects_final.glb"),
                    relation_edges=rel_edges,
                )
                logger.info(
                    f"[v7_8] Final GLB: {len(final_objects)}/{len(global_objects)} objects "
                    f"(removed {len(result.get('removed_indices', []))})"
                )
            eval_objects = final_objects
            phase10_completed = True
        except Exception as e:
            logger.warning(f"[v7_8] Phase 10 failed (skipped): {e}", exc_info=True)
        timings["10_classify"] = time.time() - t

    # ─── Phase 10.5: RGB_D_for_next 프레임에 대한 raw mask + index 저장 ────
    # downstream scene-update 모듈이 detection 없이 mask 를 바로 쓸 수 있도록,
    # Phase 10 에서 만든 RGB_D_for_next/ 의 export_frames 에 한해 각 객체의
    # bool mask 를 npz 로 저장하고 frame ↔ object_index 매핑을 JSON 으로 따로 남긴다.
    #
    # 정합성 정책: Phase 10 가 완료된 경우만 수행. obj["index"] (Phase 10 surviving
    # 객체에 부여된 canonical idx) 가 nodes.json 의 인덱스와 일치하므로 다운스트림
    # 매칭이 깨지지 않는다. Phase 10 skip 시 → 스킵.
    t = time.time()
    if not phase10_completed:
        logger.info(
            "[v7_8] RGB_D_for_next masks: Phase 10 not completed → skipped "
            "(scene-update consumes the post-Phase-10 indexing)"
        )
    else:
        try:
            rgbd_dir = os.path.join(save_dir, "RGB_D_for_next")
            frames_meta_path = os.path.join(rgbd_dir, "frames_meta.json")
            if not os.path.isfile(frames_meta_path):
                logger.warning(
                    f"[v7_8] frames_meta.json not found at {frames_meta_path}; "
                    f"skipping RGB_D_for_next mask export"
                )
            else:
                with open(frames_meta_path, "r", encoding="utf-8") as _f:
                    _frames_meta = json.load(_f)

                # obj_id (UUID 문자열) → canonical index 매핑
                # final_objects 에는 obj["index"] = i (전역 global_objects 의 i) 가 박혀 있음
                # → nodes.json 의 objects[i] 와 정확히 동일.
                _obj_id_to_index: Dict[str, int] = {}
                for _o in eval_objects:
                    _oid = str(_o.get("id"))
                    _oidx = _o.get("index")
                    if _oid is None or _oidx is None:
                        continue
                    _obj_id_to_index[_oid] = int(_oidx)

                masks_subdir = os.path.join(rgbd_dir, "masks")
                os.makedirs(masks_subdir, exist_ok=True)

                _idx_frames: List[Dict[str, Any]] = []
                _saved_with_masks = 0
                _saved_empty = 0
                _skipped_oor = 0

                for _row in _frames_meta.get("frames", []):
                    _sample_idx = int(_row["sample_idx"])
                    _rgb_name = _row.get("rgb")
                    if _rgb_name is None:
                        continue

                    _entries = all_mask_object_map.get(_sample_idx, [])
                    # entries: list of (mask, obj_id, conf) (3-tuple, mask=bool H×W)

                    _frame_npz: Dict[str, np.ndarray] = {}
                    _obj_idx_list: List[int] = []
                    _conf_list: List[float] = []
                    _seen_idx: set = set()

                    for _entry in _entries:
                        if len(_entry) < 2:
                            continue
                        _m = _entry[0]
                        _oid = str(_entry[1])
                        _conf = float(_entry[2]) if len(_entry) >= 3 else 0.0
                        if _oid not in _obj_id_to_index:
                            continue  # Phase 10 에서 제거된 객체
                        _oidx = _obj_id_to_index[_oid]
                        if _oidx in _seen_idx:
                            # 같은 객체에 mask 가 여러 개 있으면 OR 로 합침
                            _key = f"obj_{_oidx:04d}"
                            _frame_npz[_key] = (
                                _frame_npz[_key] | np.asarray(_m, dtype=bool)
                            )
                            continue
                        _seen_idx.add(_oidx)
                        _key = f"obj_{_oidx:04d}"
                        _frame_npz[_key] = np.asarray(_m, dtype=bool)
                        _obj_idx_list.append(int(_oidx))
                        _conf_list.append(_conf)

                    _base, _ = os.path.splitext(_rgb_name)
                    _mask_filename = f"{_base}_masks.npz"
                    _mask_path = os.path.join(masks_subdir, _mask_filename)
                    _mask_rel = os.path.join("masks", _mask_filename)

                    if _frame_npz:
                        np.savez_compressed(_mask_path, **_frame_npz)
                        _saved_with_masks += 1
                        _idx_frames.append({
                            "sample_idx": _sample_idx,
                            "rgb": _rgb_name,
                            "depth": _row.get("depth"),
                            "masks_file": _mask_rel,
                            "object_indices": _obj_idx_list,
                            "confidences": _conf_list,
                            "image_size": [
                                int(cfg.IMAGE_SIZE[1]),  # H
                                int(cfg.IMAGE_SIZE[0]),  # W
                            ],
                        })
                    else:
                        _saved_empty += 1
                        _idx_frames.append({
                            "sample_idx": _sample_idx,
                            "rgb": _rgb_name,
                            "depth": _row.get("depth"),
                            "masks_file": None,
                            "object_indices": [],
                            "confidences": [],
                            "image_size": [
                                int(cfg.IMAGE_SIZE[1]),
                                int(cfg.IMAGE_SIZE[0]),
                            ],
                        })

                _idx_payload = {
                    "num_frames": len(_idx_frames),
                    "num_frames_with_masks": int(_saved_with_masks),
                    "num_frames_empty": int(_saved_empty),
                    "out_of_range": int(_skipped_oor),
                    "mask_dir": "masks",
                    "mask_file_pattern": "<rgb_basename>_masks.npz",
                    "mask_dtype": "bool",
                    "key_pattern": "obj_{index:04d}",
                    "matches": (
                        "key int(index) == nodes.json objects[index].index "
                        "== global canonical object index (post-Phase 10)"
                    ),
                    "frames": _idx_frames,
                }
                _idx_path = os.path.join(rgbd_dir, "frame_object_index.json")
                with open(_idx_path, "w", encoding="utf-8") as _f:
                    json.dump(_idx_payload, _f, indent=2, ensure_ascii=False)

                logger.info(
                    f"[v7_8] RGB_D_for_next masks: with_masks={_saved_with_masks}, "
                    f"empty={_saved_empty} → {masks_subdir} | index → {_idx_path}"
                )
        except Exception as e:
            logger.warning(
                f"[v7_8] RGB_D_for_next mask export failed: {e}", exc_info=True
            )
    timings["10b_rgbd_masks_export"] = time.time() - t

    # ─── Phase 11: HOV-SG-compatible semseg export ──────────────────────
    # Export after Phase 10 so GPT-removed objects are excluded. If Phase 10
    # is explicitly skipped, fall back to the post-Phase-8/9 global objects.
    t = time.time()
    if os.environ.get("V7_8_SKIP_CLASSIFICATION", "0") != "1" and not phase10_completed:
        logger.warning(
            "[semseg_export] Phase 10 did not complete; skipping semseg export "
            "to avoid evaluating unfiltered objects"
        )
    else:
        export_hovsg_semseg_feature_map(
            objects=eval_objects,
            save_dir=save_dir,
            scene_name=scene_name,
            coord_meta=scene_meta.get("coord_align", {}),
            feature_key="clip_feature",
        )
    timings["11_semseg_export"] = time.time() - t

    # 타이밍 요약
    total = sum(timings.values())
    logger.info("=" * 60)
    for stage, sec in timings.items():
        logger.info(f"  {stage:<25s}: {sec:7.2f}s  ({sec / total * 100:.1f}%)")
    logger.info(f"  {'TOTAL':<25s}: {total:7.2f}s")
    logger.info("=" * 60)

    # API usage summary (best-effort; safe even if no GPT calls happened).
    try:
        from mapping import api_usage as _api_usage
        for line in _api_usage.summary_lines():
            logger.info(line)
    except Exception as e:
        logger.warning(f"[api_usage] summary print failed: {e}")

    return eval_objects


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=list(cfg.DATASETS.keys()) + ["demo"],
        default=None,
    )
    parser.add_argument("--replica", action="store_true")
    parser.add_argument(
        "--save_dir", type=str, default=None,
        help="cfg.SAVE_DIR을 덮어쓰는 절대 경로. 병렬 실행시 race 회피용."
    )
    args = parser.parse_args()

    # v7_7: process_pcd를 v7_7 버전으로 monkey-patch (이 프로세스 한정)
    # main() 안에서 호출하므로 v7_7 모듈을 단순 import만 하는 다른 코드는 영향 없음.
    from mapping.pcd_utils_v7_7 import activate_v7_7_pcd
    activate_v7_7_pcd(
        keep_ratio=KEEP_CLUSTER_RATIO_V7_7,
        max_fragment_dist=MAX_FRAGMENT_DIST_V7_7,
    )

    wall_start = time.time()
    objects = run_pipeline(
        dataset=args.dataset, use_replica=args.replica,
        save_dir=args.save_dir,
    )
    elapsed = time.time() - wall_start
    logger.info(f"v7_7 pipeline completed: {len(objects)} objects in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
