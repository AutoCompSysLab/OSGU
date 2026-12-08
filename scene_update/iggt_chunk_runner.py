"""IGGT chunk forward 래퍼.

scene_update 의 두 forward 패턴:
  - **forward #1** (keyframe 선정): 새 chunk 의 raw frame 들만 IGGT 통과 → part_feat
  - **forward #2** (매칭용 feature): anchor frames + selected new keyframes 같이 통과

둘 다 ``mapping.feature_alignment._forward_iggt_chunk`` 의 단일 chunk 형태 호출.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def load_iggt(model_path: str):
    """IGGT 모델 로드. main 의 ``load_iggt_model`` 와 동일."""
    import torch  # local import — heavy
    from iggt.models.vggt import IGGT

    logger.info(f"[iggt_runner] loading IGGT from {model_path}")
    model = IGGT()
    state = torch.load(model_path, map_location="cpu")
    # state_dict 정렬 (main 의 _align_state_dicts 와 같은 기능)
    sd = state.get("state_dict", state)
    cleaned = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        cleaned[nk] = v
    missing_unexpected = model.load_state_dict(cleaned, strict=False)
    logger.info(
        f"[iggt_runner] loaded (missing={len(missing_unexpected.missing_keys)}, "
        f"unexpected={len(missing_unexpected.unexpected_keys)})"
    )
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    return model


def forward_iggt(
    model,
    rgb_paths: List[str],
    image_size: Tuple[int, int] = (504, 336),
    device: str = "cuda",
) -> np.ndarray:
    """rgb_paths 들을 한 batch 로 IGGT 에 통과 → ``(S, H, W, D)`` float32 L2-norm.

    내부적으로 ``mapping.feature_alignment._forward_iggt_chunk`` 를 그대로 호출.
    """
    # 같은 SGGT 환경의 공유 helper 재사용 (mapping/ 은 모든 v7_8 변형이 의존하는 공용
    # 모듈이라 import 해도 다른 버전에 영향 0).
    from mapping.feature_alignment import _forward_iggt_chunk

    if not rgb_paths:
        raise ValueError("forward_iggt: empty rgb_paths")
    pf = _forward_iggt_chunk(model, rgb_paths, image_size, device)
    logger.debug(f"[iggt_runner] forward done: {pf.shape}, dtype={pf.dtype}")
    return pf
