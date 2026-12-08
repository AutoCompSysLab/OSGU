"""
mapping/detector_llmdet.py
==========================
(RAM++ | VLM | static-classes) per-frame tagging
  + LLMDet (zero-shot grounded detection)
  + SAM2 image predictor
backend. KeySG-aligned 3-stage detector.

태깅 백엔드는 3가지:
  - "ram"    : RAM++ (로컬, swin_l)  — 기존 동작 유지
  - "vlm"    : OpenAI GPT-5-mini 등 (KeySG style, mapping/vlm_tagger.py 사용)
  - "static" : init 시 use_ram_tagging/use_vlm_tagging 둘 다 False 면 cfg.CLASSES 그대로

mapping/detector.py 의 detect_frame 과 동일한 출력 dict 포맷을 보장.

Implementation references:
  - KeySG models/gsam2/gsam2.py (LLMDet+SAM2 wrapper)
  - KeySG keysg/scene_segmentor/extract_nodes.py:175 (tag → prompt)
  - KeySG models/llm/gpt_vlm.py:tag_objects_in_image (VLM 태깅 원본)
"""

import logging
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


logger = logging.getLogger(__name__)


def init_llmdet_sam2(
    llmdet_model_id: str = "iSEE-Laboratory/llmdet_large",
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
    sam2_ckpt: str = "checkpoint/sam2.1_hiera_large.pt",
    device: str = "cuda",
    use_ram_tagging: bool = False,
    ram_plus_ckpt: Optional[str] = None,
    ram_image_size: int = 384,
    use_vlm_tagging: bool = False,
    vlm_provider: str = "openai",
    vlm_model: str = "gpt-5-mini",
    vlm_max_tags: int = 50,
    vlm_exclude_background: bool = False,
    vlm_background_labels: tuple = ("wall", "floor", "ceiling"),
) -> Dict:
    """
    LLMDet zero-shot detector + SAM2 image predictor 초기화.
    태깅 백엔드는 RAM++ / VLM / static 중 택일.
    use_ram_tagging 과 use_vlm_tagging 동시에 True 면 ValueError.
    """
    if use_ram_tagging and use_vlm_tagging:
        raise ValueError(
            "use_ram_tagging and use_vlm_tagging are mutually exclusive."
        )

    logger.info(f"Loading LLMDet: {llmdet_model_id}")
    processor = AutoProcessor.from_pretrained(llmdet_model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        llmdet_model_id
    ).to(device)
    model.eval()

    logger.info(f"Loading SAM2 image predictor: {sam2_ckpt}")
    sam2_model = build_sam2(sam2_config, sam2_ckpt, device=device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)

    handles = {
        "llmdet_processor": processor,
        "llmdet_model": model,
        "sam2_predictor": sam2_predictor,
        "device": device,
        "use_ram_tagging": False,
        "use_vlm_tagging": False,
    }

    if use_ram_tagging:
        if ram_plus_ckpt is None:
            raise ValueError("use_ram_tagging=True but ram_plus_ckpt is None")
        logger.info(f"Loading RAM++: {ram_plus_ckpt}")
        from ram import get_transform, inference_ram
        from ram.models import ram_plus
        ram_model = ram_plus(
            pretrained=ram_plus_ckpt, image_size=ram_image_size, vit="swin_l"
        )
        ram_model.eval()
        ram_model = ram_model.to(device)
        ram_transform = get_transform(image_size=ram_image_size)
        handles.update({
            "use_ram_tagging": True,
            "ram_model": ram_model,
            "ram_transform": ram_transform,
            "ram_inference": inference_ram,
        })

    if use_vlm_tagging:
        from mapping.vlm_tagger import VLMTagger
        logger.info(
            f"Initializing VLM tagger: provider={vlm_provider} model={vlm_model} max_tags={vlm_max_tags}"
        )
        vlm_tagger = VLMTagger(
            provider=vlm_provider,
            model=vlm_model,
            max_tags=vlm_max_tags,
            exclude_background=vlm_exclude_background,
            background_labels=vlm_background_labels,
        )
        handles.update({
            "use_vlm_tagging": True,
            "vlm_tagger": vlm_tagger,
            "vlm_max_tags": vlm_max_tags,
        })

    logger.info("Detection backend ready.")
    return handles


def _run_ram_plus(pil_image, handles: Dict) -> List[str]:
    """RAM++ inference → list of tag strings (e.g. ['chair', 'lamp', 'table'])."""
    img_t = handles["ram_transform"](pil_image).unsqueeze(0).to(handles["device"])
    with torch.no_grad():
        res = handles["ram_inference"](img_t, handles["ram_model"])
    # res = (en_tags, zh_tags); en_tags 는 "chair | lamp | table" 형식
    en_tags = res[0] if isinstance(res, tuple) else res
    if isinstance(en_tags, str):
        tags = [t.strip() for t in en_tags.split("|") if t.strip()]
    elif isinstance(en_tags, list):
        tags = [str(t).strip() for t in en_tags if str(t).strip()]
    else:
        tags = []
    return tags


def _run_vlm_tagger(pil_image, handles: Dict, max_tags: int) -> List[str]:
    """OpenAI VLM 한 프레임 태깅 → list of tag strings (KeySG-style)."""
    tagger = handles.get("vlm_tagger")
    if tagger is None:
        return []
    return tagger.tag_image(pil_image, max_tags=max_tags)


@torch.no_grad()
def detect_frame_llmdet(
    image_path: str,
    handles: Dict,
    target_h: int,
    target_w: int,
    classes: List[str],
    yolo_conf: float = 0.2,
    mask_area_threshold: int = 25,
    max_bbox_area_ratio: float = 0.5,
    skip_bg_classes: Optional[List[str]] = None,
    mask_conf_threshold: float = 0.0,
    max_tags_per_batch: int = 30,
    ram_max_tags: int = 50,
) -> Dict:
    """
    한 프레임에서 (optional RAM++) → LLMDet → SAM2 image 탐지 수행.

    출력 dict 포맷은 mapping/detector.py:detect_frame 과 동일:
        masks, class_ids, confidences, class_names, raw_masks, raw_class_names

    `handles["use_ram_tagging"]` 또는 `handles["use_vlm_tagging"]` 중 하나가
    True 면 해당 백엔드 (RAM++ 또는 OpenAI VLM) 로 frame 별 prompt 를 동적 생성.
    이때 class_names 는 free-form tag 문자열, class_ids 는 -1 (sentinel).
    호출자가 global tag pool 로 remap 해야 함.

    둘 다 False (static) 면 `classes` 가 prompt 로 사용되고 class_ids 는 그 안 인덱스.

    Parameters
    ----------
    image_path           : 원본 이미지 경로
    handles              : init_llmdet_sam2() 반환 dict
    target_h, target_w   : IGGT feature 해상도로 mask 리사이즈
    classes              : 정적 mode 의 prompt 또는 RAM mode fallback
    yolo_conf            : LLMDet box confidence threshold (이름 호환 유지)
    mask_area_threshold  : 최소 mask 픽셀 수
    max_bbox_area_ratio  : bbox/image 면적 비율 상한
    skip_bg_classes      : 제외할 배경 클래스 (문자열 매칭)
    mask_conf_threshold  : conf 2차 필터
    max_tags_per_batch   : LLMDet prompt batch 크기 (max_length 초과 방지)
    ram_max_tags         : RAM++ 가 너무 많은 tag 뽑을 때 상한
    """
    if skip_bg_classes is None:
        skip_bg_classes = []

    pil_image = Image.open(image_path).convert("RGB")
    img_w, img_h = pil_image.size
    np_image = np.array(pil_image)

    processor = handles["llmdet_processor"]
    model = handles["llmdet_model"]
    sam2_predictor = handles["sam2_predictor"]
    device = handles["device"]

    # ── Step A: prompt 결정 ──
    # 우선순위: VLM > RAM++ > static. 둘 다 동시에 활성화는 init 에서 차단됨.
    use_ram = handles.get("use_ram_tagging", False)
    use_vlm = handles.get("use_vlm_tagging", False)
    dynamic_tagging = False  # caller remap 트리거용 (RAM 또는 VLM 둘 다 동일 의미)

    if use_vlm:
        vlm_cap = int(handles.get("vlm_max_tags", ram_max_tags) or ram_max_tags)
        vlm_tags = _run_vlm_tagger(pil_image, handles, max_tags=vlm_cap)
        if not vlm_tags:
            # VLM 이 아무것도 못 뽑은 frame → fallback to static classes
            prompt_classes = classes
        else:
            prompt_classes = vlm_tags[:vlm_cap]
            dynamic_tagging = True
    elif use_ram:
        ram_tags = _run_ram_plus(pil_image, handles)
        if not ram_tags:
            # RAM++ 가 아무것도 못 뽑은 frame → fallback to static classes
            prompt_classes = classes
        else:
            prompt_classes = ram_tags[:ram_max_tags]
            dynamic_tagging = True
    else:
        prompt_classes = classes

    # ── Step B: LLMDet (class 가 많으면 batch) ──
    all_boxes_list, all_scores_list, all_labels_list = [], [], []
    for i in range(0, len(prompt_classes), max_tags_per_batch):
        batch_tags = prompt_classes[i : i + max_tags_per_batch]
        inputs = processor(
            images=pil_image,
            text=[batch_tags],
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(device)
        outputs = model(**inputs)
        target_sizes = torch.tensor([[img_h, img_w]], device=device)
        results = processor.post_process_grounded_object_detection(
            outputs=outputs, threshold=yolo_conf, target_sizes=target_sizes
        )
        if results and len(results[0]["boxes"]) > 0:
            all_boxes_list.append(results[0]["boxes"].cpu().numpy())
            all_scores_list.append(results[0]["scores"].cpu().numpy())
            # transformers >= 4.51: text_labels; 이전: labels
            labels = results[0].get("text_labels", results[0]["labels"])
            all_labels_list.extend([str(x) for x in labels])

    empty_return = {
        "masks": np.empty((0, target_h, target_w), dtype=bool),
        "class_ids": np.array([], dtype=int),
        "confidences": np.array([], dtype=float),
        "class_names": [],
        "raw_masks": np.empty((0, target_h, target_w), dtype=bool),
        "raw_class_names": [],
    }
    if not all_boxes_list:
        return empty_return

    boxes = np.vstack(all_boxes_list)            # (N, 4) xyxy in image coords
    scores = np.hstack(all_scores_list)          # (N,)

    # ── SAM2 image predictor: box prompt → mask ──
    sam2_predictor.set_image(np_image)
    masks, _, _ = sam2_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=boxes,
        multimask_output=False,
    )
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    masks = masks.astype(bool)

    # ── mask resize → IGGT 해상도 ──
    n_masks = masks.shape[0]
    resized_masks = np.zeros((n_masks, target_h, target_w), dtype=bool)
    for i in range(n_masks):
        resized = cv2.resize(
            masks[i].astype(np.uint8),
            (target_w, target_h),
            interpolation=cv2.INTER_NEAREST,
        )
        resized_masks[i] = resized > 0

    # ── label string → class_id 매핑 ──
    # dynamic (RAM/VLM) 모드: class_ids = -1 (caller 가 global pool 로 remap). class_names = raw 문자열.
    # 정적 모드: class_ids 는 classes 리스트 내 인덱스. 못 찾으면 -1 (drop 대상).
    all_class_names_raw = [lbl.strip() for lbl in all_labels_list[:n_masks]]

    if dynamic_tagging:
        class_ids_full = np.full(n_masks, -1, dtype=int)        # sentinel
        all_class_names = [
            n if n else f"unknown_{i}" for i, n in enumerate(all_class_names_raw)
        ]
    else:
        classes_lower = [c.lower().strip() for c in classes]
        class_ids_full = np.full(n_masks, -1, dtype=int)
        for i, lbl in enumerate(all_class_names_raw):
            key = lbl.lower()
            if key in classes_lower:
                class_ids_full[i] = classes_lower.index(key)
        all_class_names = [
            classes[c] if 0 <= c < len(classes) else f"unknown_{c}"
            for c in class_ids_full
        ]

    skip_bg_lower = set(s.lower() for s in skip_bg_classes)

    # ── 필터링 ──
    img_area = target_h * target_w
    valid_indices = []
    for i in range(n_masks):
        # 정적 모드: class_ids_full[i] < 0 이면 LLMDet label 가 classes 에 없음 → drop
        # dynamic (RAM/VLM) 모드: 항상 통과 (caller 가 remap)
        if not dynamic_tagging and class_ids_full[i] < 0:
            continue
        if scores[i] < mask_conf_threshold:
            continue
        mask_area = int(resized_masks[i].sum())
        if mask_area < mask_area_threshold:
            continue
        ys, xs = np.where(resized_masks[i])
        if len(ys) == 0:
            continue
        # Phase B patch (KeySG corner-rule): bbox 4 모서리 모두 이미지 가장자리에
        # 닿을 때만 drop. KeySG extract_nodes.py:229-235 와 동일 동작.
        # (target_h × target_w 해상도 기준 — 비율은 원본과 동일하므로 의미 같음)
        if (
            xs.min() < 0.1 * target_w
            and ys.min() < 0.1 * target_h
            and xs.max() > 0.9 * target_w
            and ys.max() > 0.9 * target_h
        ):
            continue
        # Phase A 후 max_bbox_area_ratio=1.0 이라 사실상 비활성. 명시적 보호 차원.
        bbox_area = (xs.max() - xs.min()) * (ys.max() - ys.min())
        if bbox_area / img_area > max_bbox_area_ratio:
            continue
        # skip_bg_classes 는 문자열 매칭으로 (RAM/정적 둘 다 동작)
        if all_class_names[i].lower() in skip_bg_lower:
            continue
        valid_indices.append(i)

    if not valid_indices:
        return {
            "masks": np.empty((0, target_h, target_w), dtype=bool),
            "class_ids": np.array([], dtype=int),
            "confidences": np.array([], dtype=float),
            "class_names": [],
            "raw_masks": resized_masks,
            "raw_class_names": all_class_names,
        }

    vi = np.array(valid_indices)
    return {
        "masks": resized_masks[vi],
        "class_ids": class_ids_full[vi].astype(int),     # dynamic 모드면 모두 -1 (caller remap)
        "confidences": scores[vi].astype(float),
        "class_names": [all_class_names[i] for i in vi],  # dynamic 모드면 raw tag 문자열
        "raw_masks": resized_masks,
        "raw_class_names": all_class_names,
    }
