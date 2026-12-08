"""
mapping/coord_align.py
======================
Gravity-axis alignment utility.

데이터 로더 직후 한 번 호출. up축을 추정하고 모든 데이터를 Z=up으로 회전.
detection 결과에 의존하지 않음 (카메라 extrinsic + GT world points만 사용).

전략:
  1. 카메라 prior: -mean(c2w[:, :3, 1]) → gravity up 후보 (가장 안정)
  2. RANSAC plane normal: dominant plane 법선 (보조, 기울기 보정용)
  3. 두 후보 < 30°면 RANSAC 채택, 아니면 카메라 prior
  4. R_align = up → [0,0,1] 회전 행렬
  5. world_points, c2w extrinsic 모두 R_align로 변환
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Up axis estimation
# ══════════════════════════════════════════════════════════════════════════════

def _camera_prior_up(extrinsics: np.ndarray) -> np.ndarray:
    """OpenCV convention c2w 가정 (Y_cam = down).
    -mean(c2w[:, :3, 1]) → gravity up vector in current world frame.
    """
    if extrinsics.shape[-2:] == (3, 4):
        cam_down = extrinsics[:, :3, 1]
    elif extrinsics.shape[-2:] == (4, 4):
        cam_down = extrinsics[:, :3, 1]
    else:
        raise ValueError(f"Unexpected extrinsic shape: {extrinsics.shape}")
    mean_down = cam_down.mean(axis=0)
    n = np.linalg.norm(mean_down)
    if n < 1e-6:
        raise ValueError("Camera-down vectors cancel out — cannot estimate up.")
    return -mean_down / n


def _ransac_plane_up(
    world_points: np.ndarray,
    voxel_size: float = 0.025,
    plane_thresh: float = 0.02,
) -> Optional[np.ndarray]:
    """주평면 법선을 up 후보로 반환. 부호는 '점 분포의 중앙보다 inlier가 아래'가 되도록 정렬.
    실패 시 None.
    """
    try:
        import open3d as o3d
    except ImportError:
        return None

    pts = np.asarray(world_points).reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=-1) & (np.linalg.norm(pts, axis=-1) > 0)
    pts = pts[valid]
    if len(pts) < 1000:
        return None

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd = pcd.voxel_down_sample(voxel_size)
    if len(pcd.points) < 100:
        return None

    plane, inliers = pcd.segment_plane(plane_thresh, 3, 1000)
    n = np.array(plane[:3], dtype=np.float64)
    nrm = np.linalg.norm(n)
    if nrm < 1e-6:
        return None
    n /= nrm

    pts_arr = np.asarray(pcd.points)
    inlier_proj = pts_arr[inliers] @ n
    all_proj = pts_arr @ n
    if np.median(inlier_proj) > np.median(all_proj):
        n = -n
    return n


def compute_up_axis(
    extrinsics: np.ndarray,
    world_points: Optional[np.ndarray] = None,
    agreement_deg: float = 30.0,
) -> Tuple[np.ndarray, str, float]:
    """
    Returns
    -------
    up : (3,) np.ndarray  단위 벡터 (현재 world 좌표계 내 gravity up)
    source : str  "ransac" | "camera" | "fallback_z"
    agreement_deg : float  카메라 prior와 RANSAC normal 사이 각도 (도)
    """
    try:
        up_cam = _camera_prior_up(extrinsics)
    except Exception as e:
        logger.warning(f"Camera prior failed ({e}) → fallback to world Z")
        return np.array([0.0, 0.0, 1.0]), "fallback_z", float("nan")

    if world_points is None:
        return up_cam, "camera", float("nan")

    up_ransac = _ransac_plane_up(world_points)
    if up_ransac is None:
        return up_cam, "camera", float("nan")

    cos = float(np.clip(np.dot(up_cam, up_ransac), -1.0, 1.0))
    angle = float(np.degrees(np.arccos(abs(cos))))
    if cos < 0:
        up_ransac = -up_ransac

    if angle < agreement_deg:
        return up_ransac, "ransac", angle
    return up_cam, "camera", angle


# ══════════════════════════════════════════════════════════════════════════════
# Rotation matrix construction
# ══════════════════════════════════════════════════════════════════════════════

def compute_R_align(up: np.ndarray, target_axis: str = "z") -> np.ndarray:
    """up 벡터를 target_axis 방향으로 보내는 3x3 회전 행렬.
    Rodrigues' formula. 평행/반평행 edge case 처리.
    """
    target_map = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}
    if target_axis not in target_map:
        raise ValueError(f"target_axis must be x/y/z, got {target_axis!r}")
    t = np.array(target_map[target_axis], dtype=np.float64)
    u = np.asarray(up, dtype=np.float64) / np.linalg.norm(up)

    cos = float(np.clip(np.dot(u, t), -1.0, 1.0))
    if cos > 0.99999:
        return np.eye(3)
    if cos < -0.99999:
        # 180° 회전: u에 수직인 임의 축 선택
        perp = np.cross(u, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(u, np.array([0.0, 1.0, 0.0]))
        perp /= np.linalg.norm(perp)
        K = _skew(perp)
        return np.eye(3) + 2 * K @ K  # Rodrigues with sin(180)=0, 1-cos(180)=2

    axis = np.cross(u, t)
    axis /= np.linalg.norm(axis)
    sin = float(np.sqrt(max(0.0, 1.0 - cos * cos)))
    K = _skew(axis)
    return np.eye(3) + sin * K + (1 - cos) * (K @ K)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)


# ══════════════════════════════════════════════════════════════════════════════
# Application to data
# ══════════════════════════════════════════════════════════════════════════════

def apply_R_to_world_points(world_points: np.ndarray, R: np.ndarray) -> np.ndarray:
    """world_points: (..., 3). 마지막 축에 R 적용."""
    return world_points @ R.T


def apply_R_to_extrinsics(extrinsics: np.ndarray, R: np.ndarray) -> np.ndarray:
    """c2w extrinsic (S, 3, 4) 또는 (S, 4, 4)에 R_align 적용.
    p_world_aligned = R @ p_world_old, c2w_aligned = R @ c2w_old (rotation block만 영향).
    """
    out = extrinsics.copy().astype(np.float64)
    if extrinsics.shape[-2:] == (3, 4):
        out[:, :3, :3] = R @ extrinsics[:, :3, :3]
        out[:, :3, 3] = (R @ extrinsics[:, :3, 3].T).T
        return out.astype(extrinsics.dtype)
    elif extrinsics.shape[-2:] == (4, 4):
        out[:, :3, :3] = R @ extrinsics[:, :3, :3]
        out[:, :3, 3] = (R @ extrinsics[:, :3, 3].T).T
        return out.astype(extrinsics.dtype)
    raise ValueError(f"Unexpected extrinsic shape: {extrinsics.shape}")


def gravity_align_gt_data(
    gt_data: Dict,
    target_axis: str = "z",
    enabled: bool = True,
    floor_to_zero: bool = False,
    floor_pct: float = 0.5,
) -> Dict:
    """gt_data dict를 gravity-aligned (target_axis = up) 좌표계로 변환.

    필요 키: gt_world_points (S, H, W, 3), gt_extrinsic (S, 3 or 4, 4)
    추가되는 키: up_axis_source, up_axis_agreement_deg, R_align, up_vector_pre, floor_offset
    floor_to_zero=True면 정렬 후 추가로 z 축 평행이동 (floor ≈ 0).
    """
    if not enabled:
        gt_data["R_align"] = np.eye(3)
        gt_data["up_axis_source"] = "disabled"
        gt_data["up_axis_agreement_deg"] = float("nan")
        gt_data["up_vector_pre"] = None
        gt_data["floor_offset"] = 0.0
        gt_data["floor_z"] = None
        gt_data["ceiling_z"] = None
        gt_data["room_height"] = None
        return gt_data

    up, source, agreement = compute_up_axis(
        gt_data["gt_extrinsic"], gt_data["gt_world_points"]
    )
    R = compute_R_align(up, target_axis=target_axis)

    gt_data["gt_world_points"] = apply_R_to_world_points(
        gt_data["gt_world_points"], R
    ).astype(np.float32)
    gt_data["gt_extrinsic"] = apply_R_to_extrinsics(gt_data["gt_extrinsic"], R)

    gt_data["R_align"] = R
    gt_data["up_axis_source"] = source
    gt_data["up_axis_agreement_deg"] = agreement
    gt_data["up_vector_pre"] = up
    gt_data["floor_offset"] = 0.0

    logger.info(
        f"[coord_align] up_pre={up.round(3).tolist()}, source={source}, "
        f"agreement={agreement:.2f}°, target={target_axis}=up → applied R_align"
    )

    axis_idx = {"x": 0, "y": 1, "z": 2}[target_axis]
    pts = gt_data["gt_world_points"].reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=-1) & (np.linalg.norm(pts, axis=-1) > 0)
    height_vals = pts[valid][:, axis_idx]

    if floor_to_zero:
        floor_offset = float(np.percentile(height_vals, floor_pct))
        gt_data["gt_world_points"][..., axis_idx] -= floor_offset
        gt_data["gt_extrinsic"][:, axis_idx, 3] -= floor_offset
        gt_data["floor_offset"] = floor_offset
        logger.info(
            f"[coord_align] shifted {target_axis}-axis so floor ≈ 0 "
            f"(floor_offset={floor_offset:.3f})"
        )
        gt_data["floor_z"] = 0.0
        gt_data["ceiling_z"] = float(np.percentile(height_vals, 100 - floor_pct)) - floor_offset
    else:
        gt_data["floor_z"] = float(np.percentile(height_vals, floor_pct))
        gt_data["ceiling_z"] = float(np.percentile(height_vals, 100 - floor_pct))
    gt_data["room_height"] = gt_data["ceiling_z"] - gt_data["floor_z"]
    logger.info(
        f"[coord_align] floor_z={gt_data['floor_z']:.3f}, "
        f"ceiling_z={gt_data['ceiling_z']:.3f}, room_height={gt_data['room_height']:.3f}m"
    )

    diag = verify_alignment(gt_data["gt_world_points"], gt_data["gt_extrinsic"])
    logger.info(f"[coord_align] verify: {diag}")
    return gt_data


# ══════════════════════════════════════════════════════════════════════════════
# Verification
# ══════════════════════════════════════════════════════════════════════════════

def verify_alignment(world_points: np.ndarray, extrinsics: np.ndarray) -> Dict:
    """정렬 후 분포 진단. Z축 분포가 좁고 X/Y가 넓어야 정상."""
    pts = world_points.reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=-1) & (np.linalg.norm(pts, axis=-1) > 0)
    pts = pts[valid]
    cam_t = extrinsics[:, :3, 3]
    return {
        "x_range": float(pts[:, 0].max() - pts[:, 0].min()),
        "y_range": float(pts[:, 1].max() - pts[:, 1].min()),
        "z_range": float(pts[:, 2].max() - pts[:, 2].min()),
        "z_floor_p1": float(np.percentile(pts[:, 2], 1)),
        "z_ceil_p99": float(np.percentile(pts[:, 2], 99)),
        "cam_z_std": float(cam_t[:, 2].std()),
        "cam_z_median": float(np.median(cam_t[:, 2])),
    }
