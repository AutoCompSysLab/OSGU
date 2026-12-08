"""
mapping/feature_pooling.py
==========================
Mask 영역 내 IGGT continuous instance feature → robust representative feature.

Step 1. Core region 선택 (erosion + distance transform)
Step 2. Per-pixel L2 normalize
Step 3. Distance-weighted mean pooling
"""

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# ── A+B 정제 pooling 노브 (scene_update/iggt_pool.py 와 동일) ──────────────
# A = mask erosion (경계 픽셀 제거), B = outlier 제거 (코어 내 소수 오염픽셀 제거).
ERODE_FRAC:            float = 0.12   # 침식량 = ERODE_FRAC * mask 반경(px)
OUTLIER_SIM_TAU:       float = 0.5    # robust center 와 cos sim 이 이 값 미만 = outlier
OUTLIER_PASSES:        int   = 2      # robust center 재계산 반복 횟수
OUTLIER_MIN_KEEP_FRAC: float = 0.30   # 항상 유지할 최소 픽셀 비율 (과도 제거 방지)
MIN_PIXELS_FOR_CLEAN:  int   = 12     # 픽셀이 이보다 적으면 정제 스킵 / fallback


def _get_core_mask(
    mask: np.ndarray,
    erosion_ratio: float = 0.15,
    min_core_pixels: int = 5,
) -> tuple:
    """
    Mask의 core region과 distance weight를 계산.

    Returns
    -------
    core_mask : (H, W) bool — 경계 제거된 내부 영역
    dist_map  : (H, W) float — 경계로부터의 거리 (weight용)
    """
    mask_uint8 = mask.astype(np.uint8)

    # Distance transform: 경계로부터의 거리
    dist_map = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)

    # Erosion kernel 크기: mask 크기에 비례
    mask_area = mask.sum()
    k = max(1, int(np.sqrt(mask_area) * erosion_ratio))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(mask_uint8, kernel, iterations=1)
    core_mask = eroded.astype(bool)

    # Core가 너무 작으면 원본 mask fallback
    if core_mask.sum() < min_core_pixels:
        core_mask = mask.copy()

    return core_mask, dist_map


def pool_features(
    part_feat_hw: np.ndarray,
    mask: np.ndarray,
    method: str = "weighted_mean",
) -> Optional[torch.Tensor]:
    """
    Mask 영역 내 IGGT part_feat → 대표 feature vector.

    Parameters
    ----------
    part_feat_hw : (H, W, D) — 한 프레임의 IGGT instance feature
    mask         : (H, W) bool — 객체 마스크
    method       : "weighted_mean" — core region + distance-weighted mean
                   "mean"          — simple mean (fallback)

    Returns
    -------
    (D,) L2-normalized torch.Tensor, or None
    """
    if method == "mean":
        return _simple_mean(part_feat_hw, mask)

    # ── Step 1: Core region ──
    core_mask, dist_map = _get_core_mask(mask)

    feat_core = part_feat_hw[core_mask]  # (N, D)
    if feat_core.shape[0] == 0:
        return _simple_mean(part_feat_hw, mask)

    # NaN/Inf 제거
    valid = np.isfinite(feat_core).all(axis=1)
    feat_core = feat_core[valid]
    dist_weights = dist_map[core_mask][valid]
    if feat_core.shape[0] == 0:
        return None

    # ── Step 2: Per-pixel L2 normalize ──
    norms = np.linalg.norm(feat_core, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    feat_norm = feat_core / norms

    # ── Step 3: Distance-weighted mean ──
    w = dist_weights + 1e-8
    w = w / w.sum()
    f_mean = (feat_norm * w[:, None]).sum(axis=0)

    f_mean_t = torch.from_numpy(f_mean).float()
    return F.normalize(f_mean_t, dim=0)


def _simple_mean(
    part_feat_hw: np.ndarray,
    mask: np.ndarray,
) -> Optional[torch.Tensor]:
    """Fallback: simple mean pooling."""
    feat_in_mask = part_feat_hw[mask]
    if feat_in_mask.shape[0] == 0:
        return None
    valid = np.isfinite(feat_in_mask).all(axis=1)
    feat_in_mask = feat_in_mask[valid]
    if feat_in_mask.shape[0] == 0:
        return None
    pooled = feat_in_mask.mean(axis=0)
    return F.normalize(torch.from_numpy(pooled).float(), dim=0)


# ──────────────────────────────────────────────────────────────────────────
#  A+B 정제 pooling — 인접 객체 간 IGGT instance feature bleed 제거
#  (scene_update/iggt_pool.py 의 _clean_mask_feats 와 동일 로직)
# ──────────────────────────────────────────────────────────────────────────
def _resize_mask_to(feat_hw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """mask 를 feat 의 HxW 에 맞춰 nearest-neighbor resize (같으면 그대로)."""
    H_feat, W_feat = feat_hw.shape[:2]
    H_mask, W_mask = mask.shape
    if (H_mask, W_mask) == (H_feat, W_feat):
        return mask.astype(bool)
    resized = cv2.resize(
        mask.astype(np.uint8), (W_feat, H_feat), interpolation=cv2.INTER_NEAREST
    )
    return resized.astype(bool)


def _erode_mask(m: np.ndarray) -> np.ndarray:
    """A. mask 를 크기 비례로 침식. 비거나 너무 작아지면 원본 fallback."""
    area = int(m.sum())
    if area <= 0:
        return m
    radius = (area / np.pi) ** 0.5
    iters = int(round(ERODE_FRAC * radius))
    if iters < 1:
        return m
    k = np.ones((3, 3), np.uint8)
    er = cv2.erode(m.astype(np.uint8), k, iterations=iters).astype(bool)
    if int(er.sum()) < MIN_PIXELS_FOR_CLEAN:
        return m
    return er


def _reject_outliers(feats: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """B. mask 안 픽셀 feat 중 dominant cluster 만 남김.

    robust center (현재 keep 픽셀 평균→L2) 와 cos sim 이 OUTLIER_SIM_TAU 미만인
    픽셀을 반복 제거. 과도 제거 시 sim 상위 OUTLIER_MIN_KEEP_FRAC 만 유지.
    """
    n = int(feats.shape[0])
    if n < MIN_PIXELS_FOR_CLEAN:
        return feats

    fn = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + eps)
    keep = np.ones(n, dtype=bool)
    min_keep = max(MIN_PIXELS_FOR_CLEAN, int(OUTLIER_MIN_KEEP_FRAC * n))

    for _ in range(max(1, OUTLIER_PASSES)):
        c = fn[keep].mean(axis=0)
        cn = c / (np.linalg.norm(c) + eps)
        sims = fn @ cn
        new_keep = sims >= OUTLIER_SIM_TAU
        if int(new_keep.sum()) < min_keep:
            idx = np.argsort(-sims)[:min_keep]
            new_keep = np.zeros(n, dtype=bool)
            new_keep[idx] = True
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    return feats[keep]


def _clean_mask_feats(
    part_feat_hw: np.ndarray, mask: np.ndarray
) -> Optional[np.ndarray]:
    """resize → erosion(A) → NaN/Inf 제거 → outlier 제거(B) 거친 (n_kept, D) feat."""
    if part_feat_hw is None or part_feat_hw.ndim != 3:
        return None
    m = _resize_mask_to(part_feat_hw, mask)
    if not m.any():
        return None
    m = _erode_mask(m)
    feats = part_feat_hw[m].astype(np.float32)
    if feats.size == 0:
        return None
    valid = np.isfinite(feats).all(axis=1)
    feats = feats[valid]
    if feats.shape[0] == 0:
        return None
    feats = _reject_outliers(feats)
    if feats.size == 0:
        return None
    return feats


def pool_features_ab(
    part_feat_hw: np.ndarray,
    mask: np.ndarray,
) -> Optional[torch.Tensor]:
    """A+B 정제 pooling — mask 내 IGGT part_feat → 대표 feature vector.

    A(mask erosion) + B(outlier 제거)로 인접 객체 feature bleed 를 제거한 뒤
    mean → L2 normalize. pool_features 와 호출부 호환 (반환형 동일).

    Parameters
    ----------
    part_feat_hw : (H, W, D) — 한 프레임의 IGGT instance feature
    mask         : (H, W) bool — 객체 마스크

    Returns
    -------
    (D,) L2-normalized torch.Tensor, or None
    """
    feats = _clean_mask_feats(part_feat_hw, mask)
    if feats is None:
        return None
    avg = feats.mean(axis=0).astype(np.float32)
    n = float(np.linalg.norm(avg))
    if not np.isfinite(n) or n < 1e-8:
        return None
    return F.normalize(torch.from_numpy(avg / n).float(), dim=0)
