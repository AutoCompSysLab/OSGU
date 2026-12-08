"""
mapping/alpha_clip_utils_v7_7.py
================================
v7_7 전용: alpha-CLIP 라벨 부여 + **top-1/top-2 margin** 계산.

기존 mapping/alpha_clip_utils.py는 그대로 두고, v7_7에서만 사용하는
얇은 wrapper. 기존 파일은 v7_5 등 다른 버전이 import하므로 격리 유지.

추가 기능
---------
`assign_alpha_clip_labels_v7_7(...)` 는 기존 동작 + 각 객체에:
  - obj["clip_confidence"] : top-1 cosine similarity (기존)
  - obj["clip_margin"]     : top-1 sim - top-2 sim   ← NEW
                             0에 가까울수록 모호 (suspicious 후보)
"""

import logging
from typing import Dict, List

import torch
import torch.nn.functional as F

import alpha_clip

# 기본 모듈에서 그대로 사용할 항목들 (격리: 기존 파일 수정 X)
from mapping.alpha_clip_utils import (
    init_alpha_clip_model,
    compute_class_sim_matrix,
    encode_alpha_clip,
    compute_alpha_clip_features,
)

logger = logging.getLogger(__name__)


def assign_alpha_clip_labels_v7_7(
    objects: List[Dict],
    model,
    class_names: List[str],
    device: str,
    prompt_template: str = "a {} in a scene",
) -> None:
    """
    각 object의 clip_feature와 class text embedding을 비교하여 clip_label 부여.

    기존 동작과 동일하되:
    - obj["clip_margin"] = top1_sim - top2_sim  (모호함의 정도 측정용)
    """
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
            obj["clip_margin"] = 0.0
            continue

        feat_tensor = torch.from_numpy(label_feat).unsqueeze(0)
        sim = (feat_tensor @ text_feats.T).squeeze(0)              # (N_classes,)

        # top-2
        top_vals, top_idx = sim.topk(2)
        top1_sim = float(top_vals[0])
        top2_sim = float(top_vals[1])
        best_idx = int(top_idx[0])

        obj["clip_label"]      = class_names[best_idx]
        obj["clip_confidence"] = top1_sim
        obj["clip_margin"]     = top1_sim - top2_sim                # ← NEW
        labeled += 1

    logger.info(f"[v7_7] Alpha-CLIP labels assigned: {labeled} objects (with margin)")
