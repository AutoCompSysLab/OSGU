"""새 시퀀스 (next_results + next_traj.txt) 로더.

데이터셋은 AI2THOR (FloorPlan) — initial run 과 같은 포맷이지만 prefix 만 ``next_*``.

  <new_target_dir>/
  ├── next_results/
  │   ├── frame000000.jpg ~ frame00XXXX.jpg
  │   └── depth000000.png ~ depth00XXXX.png   (RGB 와 1:1)
  └── next_traj.txt                            (row 당 16 float c2w 4×4)

intrinsics (``cam_params.json``) 는 부모 디렉터리에 공유돼 있는 게 default
(같은 AI2THOR 카메라). SUConfig.cam_params_path 로 명시 override 가능.

이 모듈은 ``run_instance_clip_mapping_v7_8_..._for_crop.py`` 의 ``load_sequence_data``
와 같은 형태의 dict 를 반환한다 — 다운스트림 IGGT/감지 코드가 동일하게 다룰 수
있도록.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Pose / intrinsics helpers (run_instance_clip_mapping_v7_8_... 에서 포팅)
# ─────────────────────────────────────────────────────────────────────────────
def _load_poses_c2w(trajectory_path: str) -> np.ndarray:
    poses: List[np.ndarray] = []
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


def _unproject_depth_to_world(depth: np.ndarray, intrinsic: np.ndarray, pose_c2w: np.ndarray) -> np.ndarray:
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


# ─────────────────────────────────────────────────────────────────────────────
# Path resolution
# ─────────────────────────────────────────────────────────────────────────────
def _find_results_and_traj(new_target_dir: str) -> Tuple[str, str]:
    """``<new_target_dir>`` 안에서 next_results / next_traj.txt 를 찾는다."""
    results_dir = os.path.join(new_target_dir, "next_results")
    traj_path = os.path.join(new_target_dir, "next_traj.txt")

    # fallback: prefix 없는 변종
    if not os.path.isdir(results_dir):
        alt = os.path.join(new_target_dir, "results")
        if os.path.isdir(alt):
            results_dir = alt
    if not os.path.isfile(traj_path):
        alt = os.path.join(new_target_dir, "traj.txt")
        if os.path.isfile(alt):
            traj_path = alt

    if not os.path.isdir(results_dir):
        raise FileNotFoundError(f"next_results dir not found under {new_target_dir}")
    if not os.path.isfile(traj_path):
        raise FileNotFoundError(f"next_traj.txt not found under {new_target_dir}")
    return results_dir, traj_path


def _resolve_cam_params(new_target_dir: str, explicit: Optional[str]) -> str:
    """cam_params.json 위치 결정 (CLI 인자 → 부모 → 조부모 순)."""
    if explicit and os.path.isfile(explicit):
        return explicit
    for candidate in (
        os.path.join(new_target_dir, "cam_params.json"),
        os.path.join(os.path.dirname(new_target_dir.rstrip("/")), "cam_params.json"),
        os.path.join(os.path.dirname(os.path.dirname(new_target_dir.rstrip("/"))), "cam_params.json"),
    ):
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"cam_params.json not found near {new_target_dir}. "
        f"Pass SUConfig.cam_params_path explicitly."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def load_next_sequence(
    new_target_dir: str,
    *,
    image_size: Tuple[int, int],            # (W, H) — SGGT cfg.IMAGE_SIZE convention
    cam_params_path: Optional[str] = None,
    stride: int = 1,
    apply_initial_coord_align: bool = True,
    initial_scene_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """새 시퀀스 로드. 반환 dict 는 ``load_sequence_data`` 와 호환 형태.

    apply_initial_coord_align=True 이고 initial_scene_meta 가 주어지면
    initial run 의 ``first_pose_inv`` 를 새 raw c2w 에 곱하여
    같은 world frame 으로 정합. (re-relativization 안 함)
    """
    results_dir, traj_path = _find_results_and_traj(new_target_dir)
    cam_path = _resolve_cam_params(new_target_dir, cam_params_path)

    # ─── 파일 리스트 ───
    all_frames = sorted(
        f for f in os.listdir(results_dir)
        if f.startswith("frame") and f.endswith(".jpg")
    )
    all_depths = sorted(
        f for f in os.listdir(results_dir)
        if f.startswith("depth") and f.endswith(".png")
    )
    image_paths = [os.path.join(results_dir, f) for f in all_frames[::stride]]
    depth_paths = [os.path.join(results_dir, f) for f in all_depths[::stride]]
    if not image_paths:
        raise RuntimeError(f"No frame*.jpg under {results_dir}")
    if len(image_paths) != len(depth_paths):
        raise RuntimeError(
            f"next mismatch: images={len(image_paths)}, depths={len(depth_paths)}"
        )

    # ─── poses ───
    poses_c2w = _load_poses_c2w(traj_path)[::stride]
    if len(poses_c2w) != len(image_paths):
        raise RuntimeError(
            f"next mismatch: images={len(image_paths)}, poses={len(poses_c2w)}"
        )

    # initial coord_align 적용 — 같은 world frame 으로 가져옴
    first_pose_inv_initial: Optional[np.ndarray] = None
    if apply_initial_coord_align and initial_scene_meta is not None:
        coord = initial_scene_meta.get("coord_align", {}) or {}
        fpi = coord.get("first_pose_inv")
        if fpi is not None:
            first_pose_inv_initial = np.asarray(fpi, dtype=np.float32).reshape(4, 4)

    if first_pose_inv_initial is not None:
        poses_c2w = np.stack(
            [first_pose_inv_initial @ p for p in poses_c2w], axis=0
        )
        logger.info("[new_input_loader] applied initial first_pose_inv to new poses")

    # ─── intrinsics ───
    base_K, orig_w, orig_h, depth_scale = _load_cam_params(cam_path)
    resize_w, resize_h = image_size
    scaled_K = _scale_intrinsics(base_K, resize_h, resize_w, orig_h, orig_w)

    # ─── depth 로드 + world point unproject ───
    # ★ invalid depth(=0) 픽셀은 unproject 시 cam_pt=(0,0,0) → world_pt = camera translation
    #   이 되어 norm>0 검사를 잘못 통과함. 그래서 unproject 직후 명시적으로 (0,0,0) 강제.
    gt_depths: List[np.ndarray] = []
    gt_extrinsics: List[np.ndarray] = []
    gt_world_points: List[np.ndarray] = []
    for depth_path, pose_c2w in zip(depth_paths, poses_c2w):
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Failed to read depth: {depth_path}")
        depth = depth.astype(np.float32)
        depth = cv2.resize(depth, (resize_w, resize_h), interpolation=cv2.INTER_NEAREST)
        depth = depth / float(depth_scale)
        depth[~np.isfinite(depth)] = 0.0
        world_pts = _unproject_depth_to_world(depth, scaled_K, pose_c2w)
        # invalid 픽셀 (depth <= 0 또는 finite 아님) 명시적 (0,0,0)
        invalid = (depth <= 0.0) | (~np.isfinite(depth))
        world_pts[invalid] = 0.0
        gt_depths.append(depth)
        gt_extrinsics.append(pose_c2w[:3].astype(np.float32))
        gt_world_points.append(world_pts.astype(np.float32))

    data: Dict[str, Any] = {
        "gt_depth":        np.stack(gt_depths, axis=0),
        "gt_extrinsic":    np.stack(gt_extrinsics, axis=0),
        "gt_world_points": np.stack(gt_world_points, axis=0),
        "image_paths":     image_paths,
        "depth_paths":     depth_paths,
        "traj_path":       traj_path,
        "stride":          int(stride),
        "intrinsic":       scaled_K,
        "image_size_yx":   (int(resize_h), int(resize_w)),
        "depth_scale":     float(depth_scale),
        "applied_first_pose_inv": first_pose_inv_initial,
    }

    # Initial scene_meta 의 R_align/floor_offset 도 추가로 적용해야 한다면 이쪽에서
    # 처리. 단 first_pose_inv 이미 곱해진 poses 위에서 다시 R_align 을 좌측 곱하면
    # SGGT 의 gravity_align 결과와 정합됨.
    if apply_initial_coord_align and initial_scene_meta is not None:
        data = _apply_initial_r_align(data, initial_scene_meta)

    # ★ 변환 후 invalid (depth=0) 픽셀 재강제 (0,0,0)
    # R_align/floor_offset 이 (0,0,0) zeros 의 z 도 이동시키면 (0,0,1.578) 같은 값이
    # 되어 norm>0 검사를 통과해버림. 변환 chain 끝에 다시 명시적으로 (0,0,0).
    if "gt_world_points" in data and "gt_depth" in data:
        _invalid = data["gt_depth"] <= 0.0
        data["gt_world_points"][_invalid] = 0.0
        logger.info(
            f"[new_input_loader] invalid pixels re-zeroed after coord transform: "
            f"{int(_invalid.sum()):,} / {_invalid.size:,} ({100*_invalid.mean():.2f}%)"
        )

    logger.info(
        f"[new_input_loader] loaded: frames={len(image_paths)} "
        f"(stride={stride}), image_size={resize_w}x{resize_h}"
    )
    return data


def _apply_initial_r_align(data: Dict[str, Any], scene_meta: Dict[str, Any]) -> Dict[str, Any]:
    """initial scene_meta 의 R_align (+ floor_offset) 를 새 데이터에 적용."""
    coord = scene_meta.get("coord_align", {}) or {}
    R_align = coord.get("R_align")
    floor_offset = float(coord.get("floor_offset", 0.0) or 0.0)
    if R_align is None:
        return data

    R = np.asarray(R_align, dtype=np.float32).reshape(3, 3)

    # extrinsics (c2w 의 3×4) 회전 적용
    new_ext = []
    for e in data["gt_extrinsic"]:
        e4 = np.eye(4, dtype=np.float32)
        e4[:3, :4] = e
        e4[:3, :3] = R @ e4[:3, :3]
        e4[:3, 3] = R @ e4[:3, 3]
        new_ext.append(e4[:3].astype(np.float32))
    data["gt_extrinsic"] = np.stack(new_ext, axis=0)

    # world points 회전
    if "gt_world_points" in data:
        wp = data["gt_world_points"]      # (N, H, W, 3)
        wp = wp @ R.T
        data["gt_world_points"] = wp.astype(np.float32)

    # floor_to_zero 가 initial run 에서 적용됐다면 floor_offset 만큼 z 빼주기
    if abs(floor_offset) > 1e-9:
        # convention: initial run 에서 z += -floor_offset 였으므로 동일 부호로
        data["gt_extrinsic"][:, 2, 3] -= floor_offset
        if "gt_world_points" in data:
            data["gt_world_points"][..., 2] -= floor_offset

    logger.info(
        f"[new_input_loader] applied initial coord_align: R_align ok, "
        f"floor_offset={floor_offset:.4f}"
    )
    return data
