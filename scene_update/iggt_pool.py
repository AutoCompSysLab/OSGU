"""IGGT per-pixel feat 을 mask 안에서 pool → 객체/디텍션의 8-d feature.

인접 객체끼리 IGGT instance feature 가 새는(bleed) 것을 줄이기 위해 pooling 전
2단계 정제를 한다:

  A. **mask erosion** — mask 경계 픽셀(이웃 객체와 겹치는 영역)을 침식으로 제거,
     코어만 pooling. 침식량은 mask 크기에 비례 (feature 해상도에 무관).
  B. **outlier 제거** — mask 안 픽셀 feat 중 dominant cluster 만 남김. robust center
     (현재 keep 픽셀 평균→L2) 와 cosine sim 이 낮은 픽셀을 반복적으로 제거.

A 가 비거나 픽셀이 너무 적어지면 원본 mask 로 fallback (작은 객체 보호).
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

# ── 정제 노브 (iggt_keyframe_selector 와 같은 모듈-상수 패턴) ──────────────
ERODE_FRAC:            float = 0.12   # 침식량 = ERODE_FRAC * mask 반경(px)
OUTLIER_SIM_TAU:       float = 0.5    # robust center 와 cos sim 이 이 값 미만 = outlier
OUTLIER_PASSES:        int   = 2      # robust center 재계산 반복 횟수
OUTLIER_MIN_KEEP_FRAC: float = 0.30   # 항상 유지할 최소 픽셀 비율 (과도 제거 방지)
MIN_PIXELS_FOR_CLEAN:  int   = 12     # 픽셀이 이보다 적으면 정제 스킵 (그대로 사용)


def _resize_mask_to(feat_hw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """mask 를 feat 의 HxW 에 맞춰 nearest-neighbor resize."""
    H_feat, W_feat = feat_hw.shape[:2]
    H_mask, W_mask = mask.shape
    if (H_mask, W_mask) == (H_feat, W_feat):
        return mask.astype(bool)
    resized = cv2.resize(
        mask.astype(np.uint8), (W_feat, H_feat), interpolation=cv2.INTER_NEAREST
    )
    return resized.astype(bool)


def _erode_mask(m: np.ndarray) -> np.ndarray:
    """A. mask 를 크기 비례로 침식. 비면 원본 fallback."""
    area = int(m.sum())
    if area <= 0:
        return m
    radius = (area / np.pi) ** 0.5
    iters = int(round(ERODE_FRAC * radius))
    if iters < 1:
        return m
    k = np.ones((3, 3), np.uint8)
    er = cv2.erode(m.astype(np.uint8), k, iterations=iters).astype(bool)
    # 침식으로 비거나 픽셀이 너무 적으면 원본 사용 (작은/얇은 객체 보호)
    if int(er.sum()) < MIN_PIXELS_FOR_CLEAN:
        return m
    return er


def _reject_outliers(feats: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """B. mask 안 픽셀 feat 중 dominant cluster 만 남김.

    robust center (현재 keep 픽셀 평균→L2) 와 cos sim 이 OUTLIER_SIM_TAU 미만인
    픽셀을 제거. 너무 많이 잘리면 sim 상위 OUTLIER_MIN_KEEP_FRAC 만 유지.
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
            # 과도 제거 방지 — sim 상위 min_keep 개만 유지
            idx = np.argsort(-sims)[:min_keep]
            new_keep = np.zeros(n, dtype=bool)
            new_keep[idx] = True
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    return feats[keep]


def _clean_mask_feats(pixel_feat: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
    """resize → erosion(A) → outlier 제거(B) 거친 (n_kept, D) feat 배열."""
    if pixel_feat is None or pixel_feat.ndim != 3:
        return None
    m = _resize_mask_to(pixel_feat, mask)
    if not m.any():
        return None
    m = _erode_mask(m)
    feats = pixel_feat[m].astype(np.float32)
    if feats.size == 0:
        return None
    feats = _reject_outliers(feats)
    if feats.size == 0:
        return None
    return feats


def pool_l2(
    pixel_feat: np.ndarray,        # (H, W, D)
    mask: np.ndarray,              # (Hm, Wm) bool — 원본 해상도여도 OK
    eps: float = 1e-8,
) -> Optional[np.ndarray]:
    """mask 안 (정제된) 픽셀 IGGT feat 평균 → L2-norm.

    Returns
    -------
    (D,) float32 vector, 또는 None (mask 비어있거나 invalid 일 때).
    """
    feats = _clean_mask_feats(pixel_feat, mask)
    if feats is None:
        return None
    avg = feats.mean(axis=0).astype(np.float32)
    n = float(np.linalg.norm(avg))
    if not np.isfinite(n) or n < eps:
        return None
    return (avg / n).astype(np.float32)


def pool_sum_count(
    pixel_feat: np.ndarray,        # (H, W, D)
    mask: np.ndarray,              # (Hm, Wm) bool
) -> Optional[tuple]:
    """area-weighted aggregation 용. (sum_vec(D,), n_pixels) 반환.

    여러 anchor 의 sum 들을 합산 후 n_total 로 나누면 area-weighted mean.
    같은 객체가 anchor A 에서 큰 mask, B 에서 작은 mask 면 A 가 더 많이 기여 → 신뢰성 ↑.
    n_pixels 는 정제(erosion+outlier) 후의 픽셀 수.
    """
    feats = _clean_mask_feats(pixel_feat, mask)
    if feats is None:
        return None
    return feats.sum(axis=0).astype(np.float32), int(feats.shape[0])


def pool_l2_per_pixel_then_mean(
    pixel_feat: np.ndarray,
    mask: np.ndarray,
    eps: float = 1e-8,
) -> Optional[np.ndarray]:
    """대안 풀링: 각 픽셀 feat 를 먼저 L2-norm 한 다음 평균 → 다시 L2-norm.

    pool_l2 와 결과가 다를 수 있음 (배경/노이즈 픽셀의 영향이 다름). 디폴트는
    pool_l2 (mean → L2). 이 함수는 옵션.
    """
    feats = _clean_mask_feats(pixel_feat, mask)
    if feats is None:
        return None
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + eps
    feats = feats / norms
    avg = feats.mean(axis=0)
    n = float(np.linalg.norm(avg))
    if not np.isfinite(n) or n < eps:
        return None
    return (avg / n).astype(np.float32)
