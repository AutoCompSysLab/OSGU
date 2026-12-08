"""
mapping/clip_utils.py
=====================
객체별 대표 CLIP feature 추출 유틸리티.

- OpenMask3D: 3D coverage 기반 top-k mask 선정, multi-scale crop, mean pooling
- HOV-SG: dual crop (배경 포함 / 배경 제거), weighted fusion
- ConceptGraph: open_clip ViT-H-14 사용

feature 2종:
  - clip_feature       : 대표 feature (배경 포함 + 배경 제거 weighted fusion)
  - clip_label_feature  : 라벨용 feature (배경 포함 only, OpenMask3D 방식)
"""

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# CLIP Model Init
# ══════════════════════════════════════════════════════════════════════════════

def init_clip_model(
    device: str,
    model_name: str = "ViT-H-14",
    pretrained: str = "laion2b_s32b_b79k",
):
    """open_clip 모델 초기화. (model, preprocess, tokenizer) 반환."""
    import open_clip

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained,
    )
    clip_model = clip_model.to(device).eval()
    clip_tokenizer = open_clip.get_tokenizer(model_name)
    logger.info(f"CLIP model loaded: {model_name} ({pretrained})")
    return clip_model, clip_preprocess, clip_tokenizer


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: mask_object_map 역전
# ══════════════════════════════════════════════════════════════════════════════

def invert_mask_object_map(
    mask_object_map: Dict[int, list],
    surviving_ids: set,
) -> Dict:
    """
    {frame_idx: [(mask, obj_id, conf), ...]}
      → {obj_id: [(frame_idx, mask, conf), ...]}

    surviving_ids에 포함된 object만 수집.
    """
    obj_to_masks: Dict[int, List[Tuple[int, np.ndarray, float]]] = defaultdict(list)
    for frame_idx, entries in mask_object_map.items():
        for mask, obj_id, conf in entries:
            if obj_id in surviving_ids:
                obj_to_masks[obj_id].append((frame_idx, mask, conf))
    return dict(obj_to_masks)


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: 3D Coverage 계산
# ══════════════════════════════════════════════════════════════════════════════

def compute_3d_coverage(
    obj_points: np.ndarray,
    mask: np.ndarray,
    depth: np.ndarray,
    pose_c2w: np.ndarray,
    intrinsic: np.ndarray,
    vis_threshold: float = 0.2,
) -> float:
    """
    3D object points를 2D frame에 projection하여 coverage 계산.

    Parameters
    ----------
    obj_points   : (N, 3) — 3D 객체 전체 점 (world 좌표)
    mask         : (H, W) bool — 해당 프레임의 2D mask
    depth        : (H, W) float — 해당 프레임의 depth (m)
    pose_c2w     : (3, 4) — camera-to-world
    intrinsic    : (3, 3) — camera intrinsic
    vis_threshold: depth occlusion 허용 오차 (m)

    Returns
    -------
    coverage : float (0~1) — 3D 객체의 몇 %가 이 mask에 보이는지
    """
    N = len(obj_points)
    if N == 0:
        return 0.0

    H, W = mask.shape

    # ── c2w → w2c 변환 ──
    R = pose_c2w[:3, :3]   # (3, 3)
    t = pose_c2w[:3, 3]    # (3,)
    R_inv = R.T
    t_inv = -R_inv @ t

    # ── 3D world → camera 좌표 ──
    pts_cam = (R_inv @ obj_points.T).T + t_inv  # (N, 3)

    # ── 필터 1: 카메라 앞 (z > 0) ──
    valid = pts_cam[:, 2] > 0
    if not valid.any():
        return 0.0

    # ── 2D projection ──
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    z = pts_cam[:, 2]
    u = (fx * pts_cam[:, 0] / z + cx)
    v = (fy * pts_cam[:, 1] / z + cy)
    u_int = np.round(u).astype(int)
    v_int = np.round(v).astype(int)

    # ── 필터 2: 이미지 안 ──
    valid &= (u_int >= 0) & (u_int < W) & (v_int >= 0) & (v_int < H)
    if not valid.any():
        return 0.0

    # ── 필터 3: depth occlusion check ──
    valid_idx = np.where(valid)[0]
    sensor_depths = depth[v_int[valid_idx], u_int[valid_idx]]
    projected_depths = z[valid_idx]
    depth_ok = (sensor_depths > 0) & (
        np.abs(projected_depths - sensor_depths) <= vis_threshold
    )
    valid[valid_idx] = depth_ok
    if not valid.any():
        return 0.0

    # ── 필터 4: mask 안 ──
    valid_idx = np.where(valid)[0]
    mask_ok = mask[v_int[valid_idx], u_int[valid_idx]]
    valid[valid_idx] = mask_ok

    coverage = float(valid.sum()) / N
    return coverage


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: 3D Coverage + YOLO Conf 기반 Top-K 선정
# ══════════════════════════════════════════════════════════════════════════════

def select_topk_masks(
    mask_list: List[Tuple[int, np.ndarray, float]],
    obj_points: np.ndarray,
    gt_depth: np.ndarray,
    gt_extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    k: int = 5,
    coverage_weight: float = 0.5,
    vis_threshold: float = 0.2,
    min_bbox_size: int = 10,
) -> List[Tuple[int, np.ndarray, float]]:
    """
    3D coverage + YOLO confidence 기반 top-k mask 선정.

    Parameters
    ----------
    mask_list      : [(frame_idx, mask, yolo_conf), ...]
    obj_points     : (N, 3) — 3D 객체 전체 점
    gt_depth       : (S, H, W) — 전체 depth
    gt_extrinsic   : (S, 3, 4) — 전체 camera poses (c2w)
    intrinsic      : (3, 3) — camera intrinsic
    k              : top-k 개수
    coverage_weight: α — score = α * coverage + (1-α) * yolo_conf
    vis_threshold  : depth occlusion 허용 오차 (m)
    min_bbox_size  : 최소 bbox 변 길이 (pixel)

    Returns
    -------
    topk : [(frame_idx, mask, yolo_conf), ...] — 최대 k개
    """
    if not mask_list:
        return []

    scored = []
    for frame_idx, mask, yolo_conf in mask_list:
        # bbox 크기 체크
        if mask.sum() == 0:
            continue
        ys, xs = np.where(mask)
        bbox_w = xs.max() - xs.min() + 1
        bbox_h = ys.max() - ys.min() + 1
        if bbox_w < min_bbox_size or bbox_h < min_bbox_size:
            continue

        # 3D coverage 계산
        coverage = compute_3d_coverage(
            obj_points=obj_points,
            mask=mask,
            depth=gt_depth[frame_idx],
            pose_c2w=gt_extrinsic[frame_idx],
            intrinsic=intrinsic,
            vis_threshold=vis_threshold,
        )

        # 복합 score
        score = coverage_weight * coverage + (1 - coverage_weight) * yolo_conf
        scored.append((score, coverage, frame_idx, mask, yolo_conf))

    if not scored:
        return []

    # 내림차순 정렬 → top-k
    scored.sort(key=lambda x: -x[0])
    actual_k = min(k, len(scored))

    topk = [(f, m, c) for _, _, f, m, c in scored[:actual_k]]

    # 로깅
    for rank, (sc, cov, f, m, conf) in enumerate(scored[:actual_k]):
        logger.debug(
            f"  top-{rank}: frame={f}, coverage={cov:.3f}, "
            f"yolo_conf={conf:.3f}, score={sc:.3f}"
        )

    return topk


# ══════════════════════════════════════════════════════════════════════════════
# Mask → 원본 해상도 resize
# ══════════════════════════════════════════════════════════════════════════════

def _resize_mask_to_image(mask: np.ndarray, img_h: int, img_w: int) -> np.ndarray:
    """mask를 원본 이미지 해상도로 resize (nearest interpolation)."""
    mask_h, mask_w = mask.shape
    if mask_h == img_h and mask_w == img_w:
        return mask
    resized = cv2.resize(
        mask.astype(np.uint8), (img_w, img_h),
        interpolation=cv2.INTER_NEAREST,
    )
    return resized.astype(bool)


def _load_original_image(image_path: str) -> np.ndarray:
    """원본 해상도 이미지 로드 → (H, W, 3) RGB uint8."""
    img = cv2.imread(image_path)
    if img is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ══════════════════════════════════════════════════════════════════════════════
# Multi-Scale Dual Crop 생성
# ══════════════════════════════════════════════════════════════════════════════

def _mask_to_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """mask → (x1, y1, x2, y2) tight bbox."""
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _expand_bbox(
    x1: int, y1: int, x2: int, y2: int,
    level: int,
    expansion_ratio: float,
    img_h: int, img_w: int,
) -> Tuple[int, int, int, int]:
    """OpenMask3D multi-scale bbox expansion."""
    if level == 0:
        return x1, y1, x2, y2
    x_exp = int((x2 - x1) * expansion_ratio) * level
    y_exp = int((y2 - y1) * expansion_ratio) * level
    return (
        max(0, x1 - x_exp),
        max(0, y1 - y_exp),
        min(img_w, x2 + x_exp),
        min(img_h, y2 + y_exp),
    )


def create_dual_crops(
    image: np.ndarray,
    mask: np.ndarray,
    num_levels: int = 3,
    expansion_ratio: float = 0.1,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Dual crop 생성: 배경 포함 + 배경 제거, 각각 multi-scale.

    Parameters
    ----------
    image : (H, W, 3) uint8 — 원본 해상도
    mask  : (H, W) bool — 원본 해상도와 동일해야 함

    Returns
    -------
    crops_with_bg : [crop_level0, crop_level1, ...]
    crops_no_bg   : [crop_level0, crop_level1, ...]
    """
    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = _mask_to_bbox(mask)

    # 배경 제거 이미지 (HOV-SG: image * mask)
    masked_image = image * np.expand_dims(mask.astype(np.uint8), axis=-1)

    crops_with_bg = []
    crops_no_bg = []

    for level in range(num_levels):
        bx1, by1, bx2, by2 = _expand_bbox(
            x1, y1, x2, y2, level, expansion_ratio, img_h, img_w,
        )
        crops_with_bg.append(image[by1:by2, bx1:bx2].copy())
        crops_no_bg.append(masked_image[by1:by2, bx1:bx2].copy())

    return crops_with_bg, crops_no_bg


def create_multiscale_crops(
    image: np.ndarray,
    mask: np.ndarray,
    num_levels: int = 3,
    expansion_ratio: float = 0.1,
) -> List[np.ndarray]:
    """
    OpenMask3D multi-scale crops (배경 포함, masking 없음).

    Returns
    -------
    crops : [crop_level0, crop_level1, ...] — 각 level의 bbox crop
    """
    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = _mask_to_bbox(mask)

    crops = []
    for level in range(num_levels):
        bx1, by1, bx2, by2 = _expand_bbox(
            x1, y1, x2, y2, level, expansion_ratio, img_h, img_w,
        )
        crops.append(image[by1:by2, bx1:bx2].copy())

    return crops


def create_soft_masking_crop(
    image: np.ndarray,
    mask: np.ndarray,
    sigma: float = 20.0,
) -> np.ndarray:
    """
    Soft masking crop: mask 내부는 원본, 외부는 gaussian blur.
    tight bbox로 crop하여 반환.

    output = mask * image + (1 - mask) * blurred(image)
    """
    # Gaussian blur
    ksize = int(sigma * 6) | 1  # 홀수 보장
    blurred = cv2.GaussianBlur(image, (ksize, ksize), sigma)

    # Soft masking
    mask_3ch = np.expand_dims(mask.astype(np.float32), axis=-1)
    soft = (mask_3ch * image.astype(np.float32) +
            (1.0 - mask_3ch) * blurred.astype(np.float32))
    soft = np.clip(soft, 0, 255).astype(np.uint8)

    # Tight bbox crop
    x1, y1, x2, y2 = _mask_to_bbox(mask)
    return soft[y1:y2, x1:x2].copy()


# ══════════════════════════════════════════════════════════════════════════════
# CLIP Encode (Batch)
# ══════════════════════════════════════════════════════════════════════════════

def encode_crops_batch(
    crops: List[np.ndarray],
    clip_model,
    clip_preprocess,
    device: str,
    batch_size: int = 32,
) -> torch.Tensor:
    """
    crop 리스트 → CLIP feature 텐서 (N, D). L2 normalized.
    """
    if not crops:
        return torch.zeros(0)

    preprocessed = []
    for crop in crops:
        pil_img = Image.fromarray(crop)
        preprocessed.append(clip_preprocess(pil_img))

    all_feats = []
    for i in range(0, len(preprocessed), batch_size):
        batch = torch.stack(preprocessed[i : i + batch_size]).to(device)
        with torch.no_grad():
            feats = clip_model.encode_image(batch).float()
            feats = F.normalize(feats, dim=-1)
        all_feats.append(feats.cpu())

    return torch.cat(all_feats, dim=0)  # (N, D)


def encode_mask_pooling(
    image: np.ndarray,
    mask: np.ndarray,
    clip_model,
    clip_preprocess,
    device: str,
) -> Optional[torch.Tensor]:
    """
    Mask pooling: CLIP ViT의 patch-level feature map에서 mask 내부만 pooling.
    배경 영향 완전 제거. FC-CLIP / DenseCLIP 방식.

    Parameters
    ----------
    image : (H, W, 3) uint8
    mask  : (H, W) bool
    clip_model : OpenCLIP 모델
    clip_preprocess : OpenCLIP 전처리

    Returns
    -------
    (D,) L2-normalized feature tensor, or None
    """
    if mask.sum() == 0:
        return None

    # 이미지 전처리 (224x224로 resize)
    pil_img = Image.fromarray(image)
    img_tensor = clip_preprocess(pil_img).unsqueeze(0).to(device)  # (1, 3, 224, 224)

    visual = clip_model.visual

    with torch.no_grad():
        # ViT forward 분해: patch-level feature 추출
        x = visual.conv1(img_tensor)  # (1, D, grid_h, grid_w)
        grid_h, grid_w = x.shape[2], x.shape[3]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # (1, N_patches, D)
        x = torch.cat([visual.class_embedding.unsqueeze(0).expand(x.shape[0], -1, -1), x], dim=1)
        x = x + visual.positional_embedding
        x = visual.ln_pre(x)
        x = x.permute(1, 0, 2)  # (seq, B, D)
        x = visual.transformer(x)
        x = x.permute(1, 0, 2)  # (B, seq, D)

        # patch tokens만 (cls token 제외)
        patch_tokens = x[:, 1:, :]  # (1, grid_h*grid_w, D)
        patch_features = patch_tokens.reshape(1, grid_h, grid_w, -1)  # (1, grid_h, grid_w, D)

    # mask를 patch grid 크기로 resize
    mask_resized = F.interpolate(
        torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0),
        size=(grid_h, grid_w),
        mode='bilinear',
    ).squeeze() > 0.5  # (grid_h, grid_w)

    if mask_resized.sum() == 0:
        return None

    # mask 내부 patch만 pooling
    masked_features = patch_features[0][mask_resized]  # (N_masked, D_raw=1280)
    pooled = masked_features.mean(dim=0)  # (D_raw,)

    # ln_post + projection (1280 → 1024, encode_image와 동일한 차원으로)
    with torch.no_grad():
        pooled = visual.ln_post(pooled)
        if visual.proj is not None:
            pooled = pooled @ visual.proj  # (D_proj=1024,)

    pooled = F.normalize(pooled, dim=0)

    return pooled.cpu()


# ══════════════════════════════════════════════════════════════════════════════
# 객체별 CLIP Feature 계산 (Orchestrator)
# ══════════════════════════════════════════════════════════════════════════════

def compute_object_clip_features(
    obj_to_masks: Dict,
    objects: List[Dict],
    image_paths: List[str],
    clip_model,
    clip_preprocess,
    device: str,
    gt_depth: np.ndarray,
    gt_extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    top_k: int = 5,
    num_levels: int = 3,
    expansion_ratio: float = 0.1,
    masked_weight: float = 0.75,
    coverage_weight: float = 0.5,
    vis_threshold: float = 0.2,
    min_bbox_size: int = 10,
) -> None:
    """
    각 object에 대해 2종의 CLIP feature를 계산:
      - clip_feature       : 대표 feature (배경 포함 + 배경 제거 weighted fusion)
      - clip_label_feature  : 라벨용 feature (배경 포함 only, OpenMask3D 방식)

    3D coverage + YOLO confidence 기반 top-k mask 선정.
    원본 해상도 이미지에서 crop 수행.
    """
    obj_id_to_obj = {obj["id"]: obj for obj in objects}
    processed = 0
    skipped = 0

    # 원본 이미지 캐시
    _img_cache: Dict[int, np.ndarray] = {}

    def _get_original_image(frame_idx: int) -> np.ndarray:
        if frame_idx not in _img_cache:
            _img_cache[frame_idx] = _load_original_image(image_paths[frame_idx])
        return _img_cache[frame_idx]

    for obj_id, mask_list in obj_to_masks.items():
        obj = obj_id_to_obj.get(obj_id)
        if obj is None:
            continue

        # 3D object points
        obj_points = np.asarray(obj["pcd"].points)

        # Top-k 선정 (3D coverage + YOLO conf)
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

        # Dual crop 수집 (원본 해상도)
        all_crops_bg = []
        all_crops_no_bg = []

        for frame_idx, mask, _ in topk:
            orig_img = _get_original_image(frame_idx)
            orig_h, orig_w = orig_img.shape[:2]

            # mask를 원본 해상도로 resize
            mask_resized = _resize_mask_to_image(mask, orig_h, orig_w)

            crops_bg, crops_no_bg = create_dual_crops(
                image=orig_img,
                mask=mask_resized,
                num_levels=num_levels,
                expansion_ratio=expansion_ratio,
            )
            all_crops_bg.extend(crops_bg)
            all_crops_no_bg.extend(crops_no_bg)

        # CLIP encode
        feats_bg = encode_crops_batch(
            all_crops_bg, clip_model, clip_preprocess, device,
        )
        feats_no_bg = encode_crops_batch(
            all_crops_no_bg, clip_model, clip_preprocess, device,
        )

        # ── 대표 feature: dual fusion (HOV-SG) + mean pooling (OpenMask3D)
        fused = masked_weight * feats_no_bg + (1 - masked_weight) * feats_bg
        fused = F.normalize(fused, dim=-1)
        clip_feat = fused.mean(dim=0)
        clip_feat = F.normalize(clip_feat, dim=0)

        # ── 라벨용 feature: 배경 포함 only + mean pooling (OpenMask3D 방식)
        label_feat = feats_bg.mean(dim=0)
        label_feat = F.normalize(label_feat, dim=0)

        obj["clip_feature"] = clip_feat.numpy()        # (D,)
        obj["clip_label_feature"] = label_feat.numpy()  # (D,)
        obj["clip_topk_frames"] = [f for f, _, _ in topk]
        processed += 1

    # 이미지 캐시 해제
    _img_cache.clear()

    logger.info(
        f"CLIP features computed: {processed} objects, {skipped} skipped"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 객체별 CLIP Feature 계산 v3 (Soft Masking Label + OpenMask3D Visual)
# ══════════════════════════════════════════════════════════════════════════════

def compute_object_clip_features_v3(
    obj_to_masks: Dict,
    objects: List[Dict],
    image_paths: List[str],
    clip_model,
    clip_preprocess,
    device: str,
    gt_depth: np.ndarray,
    gt_extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    top_k: int = 5,
    num_levels: int = 3,
    expansion_ratio: float = 0.1,
    blur_sigma: float = 20.0,
    coverage_weight: float = 1.0,
    vis_threshold: float = 0.2,
    min_bbox_size: int = 10,
) -> None:
    """
    v3: 2종 CLIP feature 계산.

      - clip_feature       : OpenMask3D multi-scale crops (배경 포함, masking 없음) → mean pool
      - clip_label_feature  : soft masking crop (배경 blur) × top-k → mean pool

    Parameters
    ----------
    blur_sigma : gaussian blur sigma for soft masking (label용)
    """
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

        # Top-k 선정 (3D coverage only)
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

        # ── 이전 방식 (multi-scale crop + soft masking)
        all_visual_crops = []
        all_label_crops = []
        for frame_idx, mask, _ in topk:
            orig_img = _get_original_image(frame_idx)
            orig_h, orig_w = orig_img.shape[:2]
            mask_resized = _resize_mask_to_image(mask, orig_h, orig_w)
            visual_crops = create_multiscale_crops(
                image=orig_img, mask=mask_resized,
                num_levels=num_levels, expansion_ratio=expansion_ratio,
            )
            all_visual_crops.extend(visual_crops)
            label_crop = create_soft_masking_crop(
                image=orig_img, mask=mask_resized, sigma=blur_sigma,
            )
            all_label_crops.append(label_crop)
        visual_feats = encode_crops_batch(all_visual_crops, clip_model, clip_preprocess, device)
        label_feats = encode_crops_batch(all_label_crops, clip_model, clip_preprocess, device)
        clip_feat = F.normalize(visual_feats.mean(dim=0), dim=0)
        label_feat = F.normalize(label_feats.mean(dim=0), dim=0)
        obj["clip_feature"] = clip_feat.numpy()
        obj["clip_label_feature"] = label_feat.numpy()
        obj["clip_topk_frames"] = [f for f, _, _ in topk]
        processed += 1

        # ── Mask pooling 방식 (전환 시 위 블록 주석 처리 후 아래 해제) ──
        # all_mask_pool_feats = []
        # for frame_idx, mask, _ in topk:
        #     orig_img = _get_original_image(frame_idx)
        #     orig_h, orig_w = orig_img.shape[:2]
        #     mask_resized = _resize_mask_to_image(mask, orig_h, orig_w)
        #     feat = encode_mask_pooling(
        #         image=orig_img, mask=mask_resized,
        #         clip_model=clip_model, clip_preprocess=clip_preprocess, device=device,
        #     )
        #     if feat is not None:
        #         all_mask_pool_feats.append(feat)
        # if all_mask_pool_feats:
        #     clip_feat = torch.stack(all_mask_pool_feats).mean(dim=0)
        #     clip_feat = F.normalize(clip_feat, dim=0)
        # else:
        #     clip_feat = None
        # obj["clip_feature"] = clip_feat.numpy() if clip_feat is not None else None
        # obj["clip_label_feature"] = clip_feat.numpy() if clip_feat is not None else None
        # obj["clip_topk_frames"] = [f for f, _, _ in topk]
        # processed += 1

    _img_cache.clear()

    logger.info(
        f"CLIP features v3 computed: {processed} objects, {skipped} skipped"
    )


# ══════════════════════════════════════════════════════════════════════════════
# CLIP Text로 Class Label 부여
# ══════════════════════════════════════════════════════════════════════════════

def assign_clip_labels(
    objects: List[Dict],
    clip_model,
    clip_tokenizer,
    class_names: List[str],
    device: str,
    prompt_template: str = "a {} in a scene",
) -> None:
    """
    각 object의 clip_label_feature (배경 포함, OpenMask3D 방식)와
    class text embedding을 비교하여 clip_label, clip_confidence를 부여.
    """
    # text feature 한 번만 계산
    prompts = [prompt_template.format(c) for c in class_names]
    text_inputs = clip_tokenizer(prompts).to(device)
    with torch.no_grad():
        text_feats = clip_model.encode_text(text_inputs).float()
        text_feats = F.normalize(text_feats, dim=-1)  # (N_classes, D)
    text_feats = text_feats.cpu()

    labeled = 0
    for obj in objects:
        # 대표 feature(clip_feature)로 라벨 부여
        # blur 라벨용으로 바꾸려면 아래 줄 주석 해제하고 clip_feature 줄 주석 처리
        label_feat = obj.get("clip_feature")
        # label_feat = obj.get("clip_label_feature")
        if label_feat is None:
            obj["clip_label"] = None
            obj["clip_confidence"] = 0.0
            continue

        feat_tensor = torch.from_numpy(label_feat).unsqueeze(0)  # (1, D)
        sim = (feat_tensor @ text_feats.T).squeeze(0)  # (N_classes,)

        best_idx = sim.argmax().item()
        obj["clip_label"] = class_names[best_idx]
        obj["clip_confidence"] = float(sim[best_idx])
        labeled += 1

    logger.info(f"CLIP labels assigned: {labeled} objects")


# ══════════════════════════════════════════════════════════════════════════════
# Export
# ══════════════════════════════════════════════════════════════════════════════

def save_clip_features(
    objects: List[Dict],
    save_path: str,
) -> None:
    """객체별 CLIP feature를 (N, D) numpy로 저장."""
    feats = []
    for obj in objects:
        clip_feat = obj.get("clip_feature")
        if clip_feat is not None:
            feats.append(clip_feat)
        else:
            dim = next(
                (o["clip_feature"].shape[0] for o in objects if o.get("clip_feature") is not None),
                1024,
            )
            feats.append(np.zeros(dim, dtype=np.float32))

    feats_array = np.stack(feats, axis=0)
    np.save(save_path, feats_array)
    logger.info(f"CLIP features saved → {save_path}  shape={feats_array.shape}")


def save_keyframe_info(
    objects: List[Dict],
    save_path: str,
) -> None:
    """각 객체의 키프레임 정보를 txt로 저장."""
    lines = []
    for idx, obj in enumerate(objects):
        topk = obj.get("clip_topk_frames", [])
        frames_str = ", ".join(str(f) for f in topk) if topk else "none"
        clip_label = obj.get("clip_label", "N/A") or "N/A"
        yolo_label = obj.get("class_name", "N/A") or "N/A"
        lines.append(
            f"object index {idx};  "
            f"yolo_label: {yolo_label};  "
            f"clip_label: {clip_label};  "
            f"keyframe images: {frames_str}"
        )

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"Keyframe info saved → {save_path}  ({len(lines)} objects)")
