"""IGGT 기반 chunk-내 keyframe 선정 — main 의 ``select_keyframes_iggt_fps_variance``
와 **동일 알고리즘**.

main 파일에 모듈 레벨로 정의돼 있지만 그쪽을 import 하면 hydra/loaders 등 무거운
의존성이 같이 끌려오므로 verbatim 포팅. 상수 (KEYFRAMES_DENOM / VARIANCE_BOOST /
MIN_KEYFRAMES) 도 같이 가져와서 일치성 유지.
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np


# main 의 기본값 그대로
KEYFRAMES_DENOM: int = 2   # K_fps = ceil(chunk_size / KEYFRAMES_DENOM)
VARIANCE_BOOST:  int = 3   # 변화량 큰 frame 추가 보강
MIN_KEYFRAMES:   int = 3


def select_keyframes_iggt_fps_variance(
    part_feat_chunk: np.ndarray,
    chunk_frame_indices: List[int],
    k_fps: Optional[int] = None,
    k_variance: int = VARIANCE_BOOST,
    min_keyframes: int = MIN_KEYFRAMES,
) -> List[int]:
    """Chunk 내부 IGGT raw part_feat 로 keyframe 선택.

    Parameters
    ----------
    part_feat_chunk : (N_total, H, W, D) float — IGGT 출력 part_feat
    chunk_frame_indices : 이 chunk 가 차지하는 frame 인덱스들 (part_feat_chunk 의
        slicing 용)
    k_fps : FPS 단계에서 뽑을 개수 (None → ceil(N/KEYFRAMES_DENOM) 자동)
    k_variance : variance boost 로 추가 보강할 frame 수
    min_keyframes : chunk 가 매우 짧을 때 하한
    """
    N = len(chunk_frame_indices)
    if N == 0:
        return []

    f_per_frame = part_feat_chunk[chunk_frame_indices]   # (N_chunk, H, W, D)
    sig = f_per_frame.reshape(N, -1, f_per_frame.shape[-1]).mean(axis=1)
    norms = np.linalg.norm(sig, axis=1, keepdims=True) + 1e-8
    sig = sig / norms

    if k_fps is None:
        k_fps = max(min_keyframes, math.ceil(N / KEYFRAMES_DENOM))
    k_fps = min(k_fps, N)

    # ── 1) FPS in feature space ──
    selected_local: List[int] = [0]
    min_dists = 1.0 - sig @ sig[0]
    while len(selected_local) < k_fps:
        next_idx = int(np.argmax(min_dists))
        if next_idx in selected_local:
            break
        selected_local.append(next_idx)
        new_dists = 1.0 - sig @ sig[next_idx]
        min_dists = np.minimum(min_dists, new_dists)

    # ── 2) Variance boost ──
    if k_variance > 0:
        sorted_kf = sorted(selected_local)
        prev_kf_idx = np.zeros(N, dtype=np.int64)
        ptr = 0
        for t in range(N):
            while ptr + 1 < len(sorted_kf) and sorted_kf[ptr + 1] <= t:
                ptr += 1
            prev_kf_idx[t] = sorted_kf[ptr]
        prev_kf_feat = sig[prev_kf_idx]
        delta = 1.0 - np.einsum("nd,nd->n", sig, prev_kf_feat)
        delta_mask = np.ones(N, dtype=bool)
        delta_mask[list(selected_local)] = False
        candidates = np.where(delta_mask)[0]
        if len(candidates) > 0:
            top = candidates[np.argsort(-delta[candidates])[:k_variance]]
            selected_local.extend(int(x) for x in top)

    selected_local = sorted(set(selected_local))
    keyframe_global = [chunk_frame_indices[i] for i in selected_local]
    return keyframe_global
