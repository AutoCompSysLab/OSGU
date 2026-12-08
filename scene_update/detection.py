"""Thin wrapper around SGGT 의 LLMDet+SAM2 detector.

scene_update 에서는 initial run 의 detector 설정을 그대로 재사용한다 (모델 가중치/
hyperparameters/tagging mode). 따로 모델을 정의/학습하지 않음.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from mapping import pipeline_config as _base_cfg
from mapping.detector_llmdet import init_llmdet_sam2, detect_frame_llmdet

logger = logging.getLogger(__name__)


def init_detector(device: str = "cuda") -> Dict[str, Any]:
    """initial run 과 동일한 LLMDet+SAM2 초기화. base cfg 의 TAGGING_MODE 그대로."""
    tagging_mode = str(getattr(_base_cfg, "TAGGING_MODE", "ram")).lower().strip()
    sggt_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sam2_ckpt = os.path.join(sggt_root, "checkpoint", "sam2.1_hiera_large.pt")

    handles = init_llmdet_sam2(
        llmdet_model_id="iSEE-Laboratory/llmdet_large",
        sam2_config="configs/sam2.1/sam2.1_hiera_l.yaml",
        sam2_ckpt=sam2_ckpt,
        device=device,
        use_ram_tagging=(tagging_mode == "ram"),
        ram_plus_ckpt=getattr(_base_cfg, "RAM_PLUS_CKPT", None),
        ram_image_size=getattr(_base_cfg, "RAM_IMAGE_SIZE", 384),
        use_vlm_tagging=(tagging_mode == "vlm"),
        vlm_provider=getattr(_base_cfg, "VLM_PROVIDER", "openai"),
        vlm_model=getattr(_base_cfg, "VLM_MODEL", "gpt-5-mini"),
        vlm_max_tags=getattr(_base_cfg, "VLM_MAX_TAGS", 50),
        vlm_exclude_background=getattr(_base_cfg, "VLM_EXCLUDE_BACKGROUND", False),
        vlm_background_labels=tuple(
            getattr(_base_cfg, "VLM_BACKGROUND_LABELS", ("wall", "floor", "ceiling"))
        ),
    )
    logger.info(f"[detection] LLMDet+SAM2 ready (tagging_mode={tagging_mode})")
    return handles


def detect_frame(
    image_path: str,
    handles: Dict[str, Any],
    *,
    image_size: Tuple[int, int],          # (W, H) — cfg.IMAGE_SIZE
    classes: List[str],
    yolo_conf: float = 0.10,
    mask_area_threshold: int = 25,
    max_bbox_area_ratio: float = 0.5,
    skip_bg_classes: Optional[List[str]] = None,
    mask_conf_threshold: float = 0.25,
) -> Dict[str, Any]:
    """단일 프레임 detection — main 의 호출 시그니처와 동일.

    Returns ``gobs`` dict: ``masks, class_ids, confidences, class_names, ...``
    """
    target_w, target_h = image_size
    return detect_frame_llmdet(
        image_path=image_path,
        handles=handles,
        target_h=int(target_h),
        target_w=int(target_w),
        classes=list(classes),
        yolo_conf=float(yolo_conf),
        mask_area_threshold=int(mask_area_threshold),
        max_bbox_area_ratio=float(max_bbox_area_ratio),
        skip_bg_classes=list(skip_bg_classes) if skip_bg_classes else [],
        mask_conf_threshold=float(mask_conf_threshold),
    )
