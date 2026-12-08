"""Before scene 의 매칭 캐시.

concept-graphs ``BeforeSceneClipGaussianCache`` 와 같은 역할이지만 IGGT 치환:

- ``obj_class``, ``obj_index``     : 객체 메타
- ``obj_to_gauss_kdtree``          : 객체별 K-Gaussian μ 들의 cKDTree (위치 매칭)
- ``obj_has_gaussians``            : (N,) bool
- ``obj_is_background``            : (N,) bool — bg skip 용
- ``obj_iggt_chunk_local``         : (N, D) float32 — chunk forward 마다 갱신되는
                                     before-side IGGT feat. 매 chunk 시작 시
                                     ``update_iggt_features`` 로 채움.

CLIP feat 은 이 버전에서는 매칭에 사용하지 않으므로 캐시에 안 둠 (필요 시 추후).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.spatial import cKDTree

from .before_loader import BeforeObject

logger = logging.getLogger(__name__)


@dataclass
class BeforeCache:
    obj_class:           List[str]
    obj_index:           List[int]                     # canonical idx
    obj_to_gauss_kdtree: List[Optional[cKDTree]]
    obj_has_gaussians:   np.ndarray                    # (N,) bool
    obj_is_background:   np.ndarray                    # (N,) bool
    feat_dim:            int                            # IGGT feat 차원 (보통 8)

    # 객체별 3D AABB (변환된 좌표계, K-Gauss 와 같은 frame)
    # bbox IoU 기반 1차 매칭 후보 필터에 사용.
    obj_bbox_min: List[Optional[np.ndarray]] = field(default_factory=list)
    obj_bbox_max: List[Optional[np.ndarray]] = field(default_factory=list)
    # 객체별 K-Gaussian μ 개수 (containment 게이트의 분모).
    obj_n_gaussians: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))

    # chunk-local IGGT feat (chunk forward 마다 갱신)
    obj_iggt_chunk_local: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    obj_iggt_valid:       np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=bool))
    # area-weighted aggregation 용 — 총 픽셀 수 (anchor pool 들의 합)
    obj_iggt_pixel_count: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))


def build_before_cache(
    before_objects: List[BeforeObject],
    feat_dim: int = 8,
) -> BeforeCache:
    """μ-KDTree + 메타 빌드. IGGT feat slot 은 0 으로 초기화."""
    N = len(before_objects)
    obj_class:   List[str] = []
    obj_index:   List[int] = []
    gauss_trees: List[Optional[cKDTree]] = []
    has_gauss:   List[bool] = []
    is_bg:       List[bool] = []
    bbox_min_list: List[Optional[np.ndarray]] = []
    bbox_max_list: List[Optional[np.ndarray]] = []
    n_gauss_list:  List[int] = []

    for o in before_objects:
        obj_class.append(o.class_name)
        obj_index.append(int(o.index))
        is_bg.append(bool(o.is_background))

        # bbox (변환된 좌표계, K-Gauss 와 같은 frame)
        if o.bbox_min is not None and o.bbox_max is not None:
            bmin = np.asarray(o.bbox_min, dtype=np.float32).reshape(-1)
            bmax = np.asarray(o.bbox_max, dtype=np.float32).reshape(-1)
            if bmin.size == 3 and bmax.size == 3 and np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax)):
                bbox_min_list.append(bmin)
                bbox_max_list.append(bmax)
            else:
                bbox_min_list.append(None)
                bbox_max_list.append(None)
        else:
            bbox_min_list.append(None)
            bbox_max_list.append(None)

        mus: List[np.ndarray] = []
        for g in (o.gaussians or []):
            mu = g.get("mu", None)
            if mu is None:
                continue
            mu = np.asarray(mu, dtype=np.float32).reshape(-1)
            if mu.size != 3 or not np.all(np.isfinite(mu)):
                continue
            mus.append(mu)
        if mus:
            arr = np.stack(mus, axis=0).astype(np.float32)
            gauss_trees.append(cKDTree(arr))
            has_gauss.append(True)
            n_gauss_list.append(int(arr.shape[0]))
        else:
            gauss_trees.append(None)
            has_gauss.append(False)
            n_gauss_list.append(0)

    cache = BeforeCache(
        obj_class=obj_class,
        obj_index=obj_index,
        obj_to_gauss_kdtree=gauss_trees,
        obj_has_gaussians=np.asarray(has_gauss, dtype=bool),
        obj_is_background=np.asarray(is_bg, dtype=bool),
        feat_dim=int(feat_dim),
        obj_bbox_min=bbox_min_list,
        obj_bbox_max=bbox_max_list,
        obj_n_gaussians=np.asarray(n_gauss_list, dtype=np.int64),
        obj_iggt_chunk_local=np.zeros((N, feat_dim), dtype=np.float32),
        obj_iggt_valid=np.zeros((N,), dtype=bool),
        obj_iggt_pixel_count=np.zeros((N,), dtype=np.int64),
    )
    n_bbox = sum(1 for b in cache.obj_bbox_min if b is not None)
    logger.info(
        f"[before_cache] built: N={N} (with_gauss={int(cache.obj_has_gaussians.sum())}, "
        f"with_bbox={n_bbox}, bg={int(cache.obj_is_background.sum())}, feat_dim={feat_dim})"
    )
    return cache


def reset_chunk_iggt(cache: BeforeCache) -> None:
    """매 chunk 시작 시 chunk-local before-IGGT feat 을 비움."""
    cache.obj_iggt_chunk_local.fill(0.0)
    cache.obj_iggt_valid.fill(False)
    cache.obj_iggt_pixel_count.fill(0)


def set_obj_iggt(cache: BeforeCache, internal_idx: int, feat: Optional[np.ndarray]) -> None:
    """chunk forward 후 anchor mask pool 결과를 객체 슬롯에 세팅."""
    if feat is None:
        return
    feat = np.asarray(feat, dtype=np.float32).reshape(-1)
    if feat.shape[0] != cache.feat_dim:
        return
    # L2 norm 보장
    n = float(np.linalg.norm(feat))
    if not np.isfinite(n) or n < 1e-8:
        return
    cache.obj_iggt_chunk_local[internal_idx] = (feat / n).astype(np.float32)
    cache.obj_iggt_valid[internal_idx] = True


def accumulate_obj_iggt(
    cache: BeforeCache,
    internal_idx: int,
    feat: Optional[np.ndarray],
) -> None:
    """(legacy, deprecated) 같은 객체 평균 누적 — area-unaware. 가능하면
    accumulate_obj_iggt_area_weighted 사용. 호환용으로 남김."""
    if feat is None:
        return
    feat = np.asarray(feat, dtype=np.float32).reshape(-1)
    if feat.shape[0] != cache.feat_dim:
        return
    if cache.obj_iggt_valid[internal_idx]:
        cache.obj_iggt_chunk_local[internal_idx] += feat
    else:
        cache.obj_iggt_chunk_local[internal_idx] = feat.copy()
        cache.obj_iggt_valid[internal_idx] = True


def accumulate_obj_iggt_area_weighted(
    cache: BeforeCache,
    internal_idx: int,
    sum_vec: Optional[np.ndarray],
    n_pixels: int,
) -> None:
    """area-weighted 누적 — pool_sum_count 의 (sum_vec, n_pixels) 를 받아 그대로 누적.

    여러 anchor 의 sum 들을 합한 뒤 마지막에 n_total 로 나누면 ``area-weighted mean``.
    객체가 anchor A 에서 큰 mask 면 그 anchor 의 sum 이 크고, 따라서 평균에 더 기여.
    """
    if sum_vec is None or n_pixels <= 0:
        return
    sv = np.asarray(sum_vec, dtype=np.float32).reshape(-1)
    if sv.shape[0] != cache.feat_dim:
        return
    if cache.obj_iggt_valid[internal_idx]:
        cache.obj_iggt_chunk_local[internal_idx] += sv
        cache.obj_iggt_pixel_count[internal_idx] += int(n_pixels)
    else:
        cache.obj_iggt_chunk_local[internal_idx] = sv.copy()
        cache.obj_iggt_pixel_count[internal_idx] = int(n_pixels)
        cache.obj_iggt_valid[internal_idx] = True


def normalize_obj_iggt(cache: BeforeCache, eps: float = 1e-8) -> None:
    """누적된 feat 을 L2-norm. accumulate 후 호출.

    pixel_count 가 0 이상이면 area-weighted: sum / n_pixels → L2-norm.
    pixel_count 가 0 (legacy accumulate 사용) 면 단순 L2-norm (호환).
    """
    pc = cache.obj_iggt_pixel_count.astype(np.float32)
    has_count = pc > 0
    # area-weighted slots: divide by pixel count first
    if has_count.any():
        denom = pc.reshape(-1, 1).copy()
        denom[denom == 0] = 1.0
        cache.obj_iggt_chunk_local[has_count] = (
            cache.obj_iggt_chunk_local[has_count] / denom[has_count]
        )
    # L2 normalize
    norms = np.linalg.norm(cache.obj_iggt_chunk_local, axis=1, keepdims=True)
    norms = np.where(norms < eps, 1.0, norms)
    cache.obj_iggt_chunk_local = (cache.obj_iggt_chunk_local / norms).astype(np.float32)
