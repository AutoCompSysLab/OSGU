"""Detection mask 의 2D 중심픽셀 → 3D world point.

concept-graphs ``change_Detection_2_maskcenter_v10_clip_bg_consec_alive_many.py``
의 ``_mask_center_pixel`` + ``_project_center_pixel_to_world`` 와 동일.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import scipy.ndimage as ndi


def mask_center_pixel(mask: np.ndarray) -> Optional[Tuple[int, int]]:
    """2D mask 의 centroid 픽셀 (cx, cy). 빈 마스크면 None."""
    if mask is None:
        return None
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return None
    ys, xs = np.where(m)
    cx = int(round(float(xs.mean())))
    cy = int(round(float(ys.mean())))
    # 중심점이 mask 바깥일 수 있으니 가장 가까운 mask 픽셀로 snap
    if not m[cy, cx]:
        # signed-distance 식 nearest-mask-pixel
        # ndi.distance_transform_edt 사용 — 외곽 점에서 mask 까지 거리
        idx_y, idx_x = np.where(m)
        d2 = (idx_y - cy) ** 2 + (idx_x - cx) ** 2
        k = int(np.argmin(d2))
        cy, cx = int(idx_y[k]), int(idx_x[k])
    return cx, cy


def project_center_pixel_to_world(
    cx: int,
    cy: int,
    mask: np.ndarray,
    depth_array: np.ndarray,
    intrinsics_4x4: np.ndarray,
    pose_4x4: np.ndarray,
    *,
    depth_scale: float = 1.0,
    center_depth_ksize: int = 5,
    min_depth: float = 1e-6,
) -> Optional[np.ndarray]:
    """(cx, cy) 픽셀 + 주변 depth median → camera ray → world point (3,).

    Parameters
    ----------
    intrinsics_4x4 : 3x3 K 또는 4x4. fx, fy, cx, cy 사용.
    pose_4x4 : c2w 4x4 (또는 3x4).
    """
    H, W = depth_array.shape[:2]
    if not (0 <= cx < W and 0 <= cy < H):
        return None

    # 중심 주변 ksize×ksize 의 valid depth median
    k = max(1, int(center_depth_ksize))
    half = k // 2
    y0, y1 = max(0, cy - half), min(H, cy + half + 1)
    x0, x1 = max(0, cx - half), min(W, cx + half + 1)
    patch = depth_array[y0:y1, x0:x1]
    m_patch = mask[y0:y1, x0:x1].astype(bool) if mask is not None else np.ones_like(patch, dtype=bool)
    valid = (patch > float(min_depth)) & np.isfinite(patch) & m_patch
    if not valid.any():
        # mask 안 무시하고 patch 전체로 한 번 더
        valid = (patch > float(min_depth)) & np.isfinite(patch)
        if not valid.any():
            return None
    z = float(np.median(patch[valid])) / float(depth_scale)
    if not np.isfinite(z) or z <= float(min_depth):
        return None

    # K
    K = np.asarray(intrinsics_4x4, dtype=np.float64)
    if K.shape == (4, 4):
        K3 = K[:3, :3]
    else:
        K3 = K[:3, :3]
    fx = float(K3[0, 0]); fy = float(K3[1, 1])
    px = float(K3[0, 2]); py = float(K3[1, 2])

    x_cam = (float(cx) - px) * z / fx
    y_cam = (float(cy) - py) * z / fy
    pt_cam_h = np.array([x_cam, y_cam, z, 1.0], dtype=np.float64)

    # pose 4x4 만들기
    P = np.asarray(pose_4x4, dtype=np.float64)
    if P.shape == (3, 4):
        P4 = np.eye(4, dtype=np.float64)
        P4[:3, :4] = P
    else:
        P4 = P

    pt_world = (P4 @ pt_cam_h)[:3]
    if not np.all(np.isfinite(pt_world)):
        return None
    return pt_world.astype(np.float32)
