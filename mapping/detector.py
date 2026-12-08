"""
mapping/detector.py
===================
YOLO-World + SAM(MobileSAM) 기반 객체 탐지 & 세그멘테이션.
Concept-graph의 detection 파이프라인을 SGGT 환경에 맞게 재구현.
"""

import logging
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO, SAM

logger = logging.getLogger(__name__)


def mask_subtract_contained(
    masks: np.ndarray,
    th1: float = 0.8,
    th2: float = 0.7,
) -> np.ndarray:
    """
    포함 관계의 mask 빼기. 큰 mask에서 작은 mask 영역을 제거.
    예: 소파 mask에서 베개 mask 영역 제거.

    Parameters
    ----------
    masks : (N, H, W) bool
    th1   : 교집합/작은bbox 비율 threshold (포함 판정)
    th2   : 교집합/큰bbox 비율 threshold

    Returns
    -------
    (N, H, W) bool — 포함된 mask가 제거된 결과
    """
    N = len(masks)
    if N <= 1:
        return masks.copy()

    # 각 mask에서 bbox 추출
    xyxy = np.zeros((N, 4), dtype=np.float32)
    for i in range(N):
        ys, xs = np.where(masks[i])
        if len(ys) == 0:
            continue
        xyxy[i] = [xs.min(), ys.min(), xs.max(), ys.max()]

    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])  # (N,)

    # Pairwise intersection
    lt = np.maximum(xyxy[:, None, :2], xyxy[None, :, :2])  # (N, N, 2)
    rb = np.minimum(xyxy[:, None, 2:], xyxy[None, :, 2:])  # (N, N, 2)
    inter = (rb - lt).clip(min=0)
    inter_areas = inter[:, :, 0] * inter[:, :, 1]  # (N, N)

    # 포함 판정: box2가 box1에 포함됨
    with np.errstate(divide='ignore', invalid='ignore'):
        inter_over_box1 = inter_areas / np.maximum(areas[:, None], 1e-8)
        inter_over_box2 = inter_over_box1.T

    contained = (inter_over_box1 < th2) & (inter_over_box2 > th1)
    contained_idx = contained.nonzero()

    mask_sub = masks.copy()
    for i in range(len(contained_idx[0])):
        mask_sub[contained_idx[0][i]] = mask_sub[contained_idx[0][i]] & (~mask_sub[contained_idx[1][i]])

    return mask_sub


def init_models(
    yolo_path: str,
    sam_path: str,
    classes: list,
) -> Tuple[YOLO, SAM]:
    """
    YOLO-World + SAM 모델 초기화.

    Parameters
    ----------
    yolo_path : YOLO-World 체크포인트 경로
    sam_path  : SAM/MobileSAM 체크포인트 경로
    classes   : YOLO-World에 설정할 탐지 클래스 리스트

    Returns
    -------
    (detection_model, sam_predictor)
    """
    logger.info(f"Loading YOLO: {yolo_path}")
    detection_model = YOLO(yolo_path)
    detection_model.set_classes(classes)

    logger.info(f"Loading SAM: {sam_path}")
    sam_predictor = SAM(sam_path)

    logger.info("Detection models ready.")
    return detection_model, sam_predictor


def detect_frame(
    image_path: str,
    detection_model: YOLO,
    sam_predictor: SAM,
    target_h: int,
    target_w: int,
    classes: list,
    yolo_conf: float = 0.1,
    mask_area_threshold: int = 25,
    max_bbox_area_ratio: float = 0.5,
    skip_bg_classes: list = None,
    mask_conf_threshold: float = 0.0,
    sam_pred_iou_thresh: float = 0.0,
) -> Optional[Dict]:
    """
    한 프레임에서 YOLO → SAM 탐지 수행.

    흐름
    ----
    1. YOLO-World(원본 해상도) → bounding boxes
    2. SAM(원본 해상도, bbox prompt) → masks
    3. masks → IGGT 해상도 (target_h × target_w)로 resize
    4. confidence/면적/배경 필터링

    Parameters
    ----------
    image_path         : 원본 이미지 경로
    detection_model    : 초기화된 YOLO-World
    sam_predictor      : 초기화된 SAM
    target_h, target_w : IGGT feature 해상도 (336, 504)
    classes            : 클래스 이름 리스트
    yolo_conf          : YOLO confidence threshold
    mask_area_threshold: 최소 mask 픽셀 수
    max_bbox_area_ratio: bbox/image 면적 비율 상한
    skip_bg_classes    : 제외할 배경 클래스
    mask_conf_threshold: mask confidence 최소 조건 (concept-graphs 방식, 0이면 비활성)

    Returns
    -------
    dict with:
        masks        : (N, target_h, target_w) bool
        class_ids    : (N,) int
        confidences  : (N,) float
        class_names  : List[str]
    None if no valid detections
    """
    if skip_bg_classes is None:
        skip_bg_classes = []

    # ── YOLO detection (원본 해상도) ──
    results = detection_model.predict(image_path, conf=yolo_conf, verbose=False)
    xyxy = results[0].boxes.xyxy

    if xyxy.numel() == 0:
        return {
            "masks": np.empty((0, target_h, target_w), dtype=bool),
            "class_ids": np.array([], dtype=int),
            "confidences": np.array([], dtype=float),
            "class_names": [],
            "raw_masks": np.empty((0, target_h, target_w), dtype=bool),
            "raw_class_names": [],
        }

    confidences = results[0].boxes.conf.cpu().numpy()
    class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

    # ── SAM segmentation (bbox prompt, 원본 해상도) ──
    sam_out = sam_predictor.predict(image_path, bboxes=xyxy, verbose=False)
    masks = sam_out[0].masks.data.cpu().numpy()  # (N, H_orig, W_orig)

    # SAM pred_iou (마스크 품질 예측값, boxes.conf에 저장됨)
    sam_pred_ious = sam_out[0].boxes.conf.cpu().numpy() if sam_out[0].boxes is not None else np.ones(masks.shape[0])

    # ── Resize masks → IGGT 해상도 ──
    n_masks = masks.shape[0]
    resized_masks = np.zeros((n_masks, target_h, target_w), dtype=bool)
    for i in range(n_masks):
        resized = cv2.resize(
            masks[i].astype(np.uint8),
            (target_w, target_h),
            interpolation=cv2.INTER_NEAREST,
        )
        resized_masks[i] = resized > 0

    # ── 필터링 ──
    img_area = target_h * target_w
    valid_indices = []

    for i in range(n_masks):
        # mask confidence 체크 (concept-graphs 방식: YOLO conf 2차 필터링)
        if confidences[i] < mask_conf_threshold:
            continue

        # SAM pred_iou 체크 (HOV-SG 방식: 마스크 품질 필터링)
        if i < len(sam_pred_ious) and sam_pred_ious[i] < sam_pred_iou_thresh:
            continue

        # mask 면적 체크
        mask_area = resized_masks[i].sum()
        if mask_area < mask_area_threshold:
            continue

        # bbox 면적 비율 체크
        ys, xs = np.where(resized_masks[i])
        if len(ys) == 0:
            continue
        bbox_area = (xs.max() - xs.min()) * (ys.max() - ys.min())
        if bbox_area / img_area > max_bbox_area_ratio:
            continue

        # 배경 클래스 제외
        cid = class_ids[i]
        if cid < len(classes) and classes[cid] in skip_bg_classes:
            continue

        valid_indices.append(i)

    # 필터링 전 전체 mask
    all_masks = resized_masks
    all_class_names = [
        classes[cid] if cid < len(classes) else f"class_{cid}"
        for cid in class_ids
    ]

    if not valid_indices:
        return {
            "masks": np.empty((0, target_h, target_w), dtype=bool),
            "class_ids": np.array([], dtype=int),
            "confidences": np.array([], dtype=float),
            "class_names": [],
            "raw_masks": all_masks,
            "raw_class_names": all_class_names,
        }

    vi = np.array(valid_indices)
    return {
        "masks": resized_masks[vi],
        "class_ids": class_ids[vi],
        "confidences": confidences[vi],
        "class_names": [
            classes[cid] if cid < len(classes) else f"class_{cid}"
            for cid in class_ids[vi]
        ],
        "raw_masks": all_masks,
        "raw_class_names": all_class_names,
    }
