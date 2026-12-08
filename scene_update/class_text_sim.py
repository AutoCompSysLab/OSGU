"""Open-vocab class label 간 텍스트 유사도(soft class gate) 유틸.

CLIP text encoder 로 두 class 라벨의 cosine sim 계산 → 게이팅:
  - sim ≥ tau     → 같은 종류 (예: doorknob ↔ door handle, statue ↔ sculpture)
  - sim < tau     → 다른 종류 (예: box ↔ table, laptop ↔ armchair)

라벨이 새로 들어오면 그때만 CLIP 인코딩 (lazy + 캐시). run 당 추가 비용 < 1초.
부분-전체 같은 경계 케이스는 ``whitelist_pairs`` (항상 통과) 로 보강.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ─── 모델 / 캐시 ────────────────────────────────────────────────────────────
_lock = threading.Lock()
_emb_cache: Dict[str, np.ndarray] = {}
_pair_cache: Dict[Tuple[str, str], float] = {}
_model = None
_tokenizer = None
_device = None


def _load_text_encoder() -> bool:
    """OpenCLIP text encoder lazy load. 한 번만 호출."""
    global _model, _tokenizer, _device
    if _model is not None:
        return True
    try:
        import open_clip
        import torch
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _model, _, _ = open_clip.create_model_and_transforms(
            "ViT-H-14", pretrained="laion2b_s32b_b79k", device=_device,
        )
        _model.eval()
        _tokenizer = open_clip.get_tokenizer("ViT-H-14")
        logger.info(f"[class_text_sim] OpenCLIP text encoder loaded (device={_device})")
        return True
    except Exception as e:
        logger.warning(f"[class_text_sim] failed to load CLIP: {e}. text gate disabled.")
        return False


def _normalize_label(s: str) -> str:
    return str(s).strip().lower()


def _encode(label: str) -> Optional[np.ndarray]:
    label = _normalize_label(label)
    if label in _emb_cache:
        return _emb_cache[label]
    if not _load_text_encoder():
        return None
    try:
        import torch
        with torch.no_grad():
            toks = _tokenizer([label]).to(_device)
            emb = _model.encode_text(toks)
            emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-8)
            v = emb[0].detach().cpu().numpy().astype(np.float32)
        _emb_cache[label] = v
        return v
    except Exception as e:
        logger.warning(f"[class_text_sim] encode failed for '{label}': {e}")
        return None


def text_sim(a: str, b: str) -> float:
    """두 class 라벨의 CLIP text cosine sim. 인코딩/페어 결과 캐시."""
    a = _normalize_label(a)
    b = _normalize_label(b)
    if a == b:
        return 1.0
    key = (a, b) if a < b else (b, a)
    with _lock:
        if key in _pair_cache:
            return _pair_cache[key]
    va = _encode(a); vb = _encode(b)
    if va is None or vb is None:
        return 1.0  # 인코더 실패 시 게이트 통과(현재 동작 보존)
    s = float(va @ vb)
    with _lock:
        _pair_cache[key] = s
    return s


# ─── 화이트리스트: 부분-전체 등 sim 낮아도 항상 같은 종류로 취급 ────────────
_DEFAULT_WHITELIST: Tuple[Tuple[str, str], ...] = (
    ("cushion", "sofa"),
    ("cushion", "couch"),
    ("cushion", "armchair"),
    ("pillow", "sofa"),
    ("pillow", "couch"),
    ("pillow", "bed"),
    ("doorknob", "door"),
    ("door handle", "door"),
    ("door knob", "door"),
    ("door doorknob", "door"),
    ("door door", "door"),
    ("drawer pull", "drawer"),
    ("drawer handle", "drawer"),
    ("handle", "cabinet"),
    ("knob", "cabinet"),
    ("knob", "drawer"),
    ("knob", "door"),
    ("handle", "door"),
    ("handle", "drawer"),
    ("seat cushion", "sofa"),
    ("seat cushion", "armchair"),
    ("back cushion", "sofa"),
)


def _normalize_whitelist(pairs: Iterable[Tuple[str, str]]) -> set:
    out = set()
    for a, b in pairs:
        a = _normalize_label(a); b = _normalize_label(b)
        if a == b: continue
        key = (a, b) if a < b else (b, a)
        out.add(key)
    return out


def class_match_score(
    a: str, b: str,
    tau: float = 0.75,
    whitelist_pairs: Optional[Iterable[Tuple[str, str]]] = None,
) -> Tuple[bool, float]:
    """게이팅 결정. 반환 (pass: bool, sim: float).

    - a == b                                : pass (sim=1)
    - (a,b) in whitelist                    : pass (sim=sim, "whitelisted")
    - text_sim(a,b) >= tau                  : pass
    - 그 외                                  : block
    """
    a = _normalize_label(a); b = _normalize_label(b)
    if a == b:
        return True, 1.0
    wl = _DEFAULT_WHITELIST if whitelist_pairs is None else tuple(whitelist_pairs)
    wlset = _normalize_whitelist(wl)
    key = (a, b) if a < b else (b, a)
    if key in wlset:
        return True, text_sim(a, b)
    s = text_sim(a, b)
    return (s >= float(tau)), s


def precompute_embeddings(labels: Iterable[str]) -> None:
    """유니크 라벨 미리 인코딩 (run 시작 시 호출용 — 워밍업)."""
    seen = set()
    for lab in labels:
        lab = _normalize_label(lab)
        if lab and lab not in seen:
            seen.add(lab)
            _encode(lab)
