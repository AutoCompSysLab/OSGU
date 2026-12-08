"""
mapping/alpha_clip_utils.py
============================
Alpha-CLIP 기반 CLIP feature 추출 유틸리티 (v7 전용).

- mask를 alpha channel로 입력 → 배경 영향 완전 제거
- multi-scale crop 불필요 (mask가 영역 지정)
- bbox crop + mask crop → Alpha-CLIP → feature
"""

import os
import sys
import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Alpha-CLIP import. Uses an installed `alpha_clip` package if available;
# otherwise falls back to a source checkout (ALPHA_CLIP_ROOT or third_party/AlphaCLIP).
_ALPHA_CLIP_ROOT = os.environ.get(
    "ALPHA_CLIP_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "AlphaCLIP"),
)
if os.path.isdir(_ALPHA_CLIP_ROOT) and _ALPHA_CLIP_ROOT not in sys.path:
    sys.path.insert(0, _ALPHA_CLIP_ROOT)
import alpha_clip

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Alpha-CLIP 모델 초기화
# ══════════════════════════════════════════════════════════════════════════════

def init_alpha_clip_model(
    alpha_vision_ckpt_pth: str,
    device: str = "cuda",
    model_name: str = "ViT-L/14",
):
    """
    Alpha-CLIP 모델 + preprocess + mask_transform + tokenizer 반환.
    """
    model, preprocess = alpha_clip.load(
        model_name,
        alpha_vision_ckpt_pth=alpha_vision_ckpt_pth,
        device=device,
    )
    model.eval()

    # Alpha-CLIP 전용 mask transform (mean=0.5, std=0.26)
    mask_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.Normalize(0.5, 0.26),
    ])

    logger.info(f"Alpha-CLIP model loaded: {model_name}")
    return model, preprocess, mask_transform


# ══════════════════════════════════════════════════════════════════════════════
# Class Name Similarity Matrix (text encoder만 사용)
# ══════════════════════════════════════════════════════════════════════════════

def compute_class_sim_matrix(
    class_names: List[str],
    model,
    device: str,
    prompt_template: str = "a {} in a scene",
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    scannet200 클래스 이름 → text encode → similarity matrix.

    Returns
    -------
    sim_matrix   : (N, N) np.ndarray — cosine similarity
    class_to_idx : {class_name: index}
    """
    prompts = [prompt_template.format(c) for c in class_names]
    text_tokens = alpha_clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text_feats = model.encode_text(text_tokens).float()
        text_feats = F.normalize(text_feats, dim=-1)
    sim_matrix = (text_feats @ text_feats.T).cpu().numpy()
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    logger.info(f"Class similarity matrix computed: {len(class_names)}x{len(class_names)}")
    return sim_matrix, class_to_idx


# ══════════════════════════════════════════════════════════════════════════════
# Alpha-CLIP feature 추출 (단일 이미지 + mask)
# ══════════════════════════════════════════════════════════════════════════════

def encode_alpha_clip(
    image: np.ndarray,
    mask: np.ndarray,
    model,
    preprocess,
    mask_transform,
    device: str,
    padding: int = 20,
) -> Optional[torch.Tensor]:
    """
    image + mask → Alpha-CLIP feature.
    bbox crop + mask crop → 224x224 resize → Alpha-CLIP.

    Parameters
    ----------
    image : (H, W, 3) uint8
    mask  : (H, W) bool
    padding : bbox 주변 padding (px)

    Returns
    -------
    (D,) L2-normalized feature tensor, or None
    """
    if mask.sum() == 0:
        return None

    # 1. mask의 tight bbox + padding
    ys, xs = np.where(mask)
    y1 = max(0, ys.min() - padding)
    y2 = min(image.shape[0], ys.max() + padding)
    x1 = max(0, xs.min() - padding)
    x2 = min(image.shape[1], xs.max() + padding)

    if (y2 - y1) < 5 or (x2 - x1) < 5:
        return None

    # 2. 이미지 + mask bbox crop
    crop_img = image[y1:y2, x1:x2]
    crop_mask = mask[y1:y2, x1:x2]

    # 3. 전처리
    pil_crop = Image.fromarray(crop_img)
    image_tensor = preprocess(pil_crop).unsqueeze(0).half().to(device)

    # mask → uint8 (0 or 255) → transform
    alpha_tensor = mask_transform((crop_mask * 255).astype(np.uint8))
    alpha_tensor = alpha_tensor.half().unsqueeze(0).to(device)

    # 4. Alpha-CLIP encode
    with torch.no_grad():
        feat = model.visual(image_tensor, alpha_tensor)
        feat = F.normalize(feat.float(), dim=-1).squeeze(0).cpu()

    return feat  # (D,)


# ══════════════════════════════════════════════════════════════════════════════
# 객체별 Alpha-CLIP feature 추출 (top-K keyframe 기반)
# ══════════════════════════════════════════════════════════════════════════════

def compute_alpha_clip_features(
    obj_to_masks: Dict,
    objects: List[Dict],
    image_paths: List[str],
    model,
    preprocess,
    mask_transform,
    device: str,
    gt_depth: np.ndarray,
    gt_extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    top_k: int = 5,
    coverage_weight: float = 1.0,
    vis_threshold: float = 0.2,
    min_bbox_size: int = 10,
    padding: int = 20,
) -> None:
    """
    각 object에 대해 Alpha-CLIP feature 계산.
    top-K keyframe 선정 → bbox crop + mask → Alpha-CLIP → mean pool.
    """
    from mapping.clip_utils import select_topk_masks, _load_original_image, _resize_mask_to_image

    obj_id_to_obj = {obj["id"]: obj for obj in objects}
    processed = 0
    skipped = 0

    _img_cache: Dict[int, np.ndarray] = {}

    def _get_original_image(frame_idx: int) -> np.ndarray:
        if frame_idx not in _img_cache:
            _img_cache[frame_idx] = _load_original_image(image_paths[frame_idx])
        return _img_cache[frame_idx]

    for obj_id, mask_list in obj_to_masks.items():
        obj = obj_id_to_obj.get(obj_id)
        if obj is None:
            continue

        obj_points = np.asarray(obj["pcd"].points)

        # Top-k 선정 (3D coverage 기반)
        topk = select_topk_masks(
            mask_list=mask_list,
            obj_points=obj_points,
            gt_depth=gt_depth,
            gt_extrinsic=gt_extrinsic,
            intrinsic=intrinsic,
            k=top_k,
            coverage_weight=coverage_weight,
            vis_threshold=vis_threshold,
            min_bbox_size=min_bbox_size,
        )

        if not topk:
            obj["clip_feature"] = None
            obj["clip_label_feature"] = None
            obj["clip_topk_frames"] = []
            skipped += 1
            continue

        # bbox crop + mask → Alpha-CLIP (1장/keyframe)
        all_feats = []
        for frame_idx, mask, _ in topk:
            orig_img = _get_original_image(frame_idx)
            orig_h, orig_w = orig_img.shape[:2]
            mask_resized = _resize_mask_to_image(mask, orig_h, orig_w)

            feat = encode_alpha_clip(
                image=orig_img,
                mask=mask_resized,
                model=model,
                preprocess=preprocess,
                mask_transform=mask_transform,
                device=device,
                padding=padding,
            )
            if feat is not None:
                all_feats.append(feat)

        if all_feats:
            clip_feat = torch.stack(all_feats).mean(dim=0)
            clip_feat = F.normalize(clip_feat, dim=0)
            obj["clip_feature"] = clip_feat.numpy()
            obj["clip_label_feature"] = clip_feat.numpy()
        else:
            obj["clip_feature"] = None
            obj["clip_label_feature"] = None

        obj["clip_topk_frames"] = [f for f, _, _ in topk]
        processed += 1

    _img_cache.clear()
    logger.info(f"Alpha-CLIP features computed: {processed} objects, {skipped} skipped")


# ══════════════════════════════════════════════════════════════════════════════
# Alpha-CLIP text로 Class Label 부여
# ══════════════════════════════════════════════════════════════════════════════

def assign_alpha_clip_labels(
    objects: List[Dict],
    model,
    class_names: List[str],
    device: str,
    prompt_template: str = "a {} in a scene",
) -> None:
    """
    각 object의 clip_feature와 class text embedding을 비교하여 clip_label 부여.
    Alpha-CLIP의 tokenizer + text encoder 사용.
    """
    # text feature 계산
    prompts = [prompt_template.format(c) for c in class_names]
    text_tokens = alpha_clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text_feats = model.encode_text(text_tokens).float()
        text_feats = F.normalize(text_feats, dim=-1)
    text_feats = text_feats.cpu()

    labeled = 0
    for obj in objects:
        label_feat = obj.get("clip_feature")
        if label_feat is None:
            obj["clip_label"] = None
            obj["clip_confidence"] = 0.0
            continue

        feat_tensor = torch.from_numpy(label_feat).unsqueeze(0)
        sim = (feat_tensor @ text_feats.T).squeeze(0)

        best_idx = sim.argmax().item()
        obj["clip_label"] = class_names[best_idx]
        obj["clip_confidence"] = float(sim[best_idx])
        labeled += 1

    logger.info(f"Alpha-CLIP labels assigned: {labeled} objects")
