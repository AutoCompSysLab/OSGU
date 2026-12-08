"""살아남은 appeared 객체에 K-Gaussian (mode='gmm') 부여.

``mapping/object_repr.compute_object_representations`` 그대로 재사용.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from .config import SUConfig

logger = logging.getLogger(__name__)


def attach_k_gaussian_to_appeared(
    objs: List[Dict[str, Any]],
    su_cfg: SUConfig,
) -> Dict[str, Any]:
    """objs 각 원소에 obj['gaussians'] / obj['gaussian_meta'] 주입 (in-place)."""
    if not objs:
        return {"num_objects_built": 0}
    from mapping.object_repr import compute_object_representations

    # appeared 객체엔 obj["is_background"] 가 없으니 False 가정.
    stats = compute_object_representations(
        objs,
        mode=str(su_cfg.obj_repr_mode),
        # 나머지 파라미터는 mapping/object_repr.py 디폴트 사용 (GMM 강화 설정)
    )
    logger.info(f"[repr_for_appeared] {stats}")
    return stats
