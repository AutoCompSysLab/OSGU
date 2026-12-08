"""Initial scene 산출물을 in-memory ``before_objects`` 로 통합 로드.

읽는 파일들 (모두 ``before_scene_dir`` 아래):

- ``{scene}_nodes.json``                       canonical 객체 노드 + scene_meta
- ``{scene}_clip_features.npy``                (N, 1024) OpenCLIP ViT-H-14 평균 feat
- ``{scene}_object_repr_meta.json``            per-gaussian (mu, Sigma, rgb, w, ...)
- ``{scene}_iggt_repr_features.npy``           (옵션) (N, 8) iggt repr (있으면 로드)
- ``RGB_D_for_next/``                          anchor 후보 frames + masks + index
   - ``frames_meta.json``
   - ``frame_object_index.json``               sample_idx 마다 어떤 객체가 보이는지
   - ``masks/<rgb_basename>_masks.npz``        per-frame {object_index: bool mask}
   - ``traj.txt``                              frame poses (c2w 4x4 flatten/row)

scene_update 모듈은 절대 이 파일들을 **수정하지 않는다**. 읽기 전용.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class BeforeObject:
    """단일 before object — concept-graphs 의 ``before_objects[i]`` 모양과 호환."""

    index: int                                  # canonical index (nodes.json의 objects[i].index)
    id: str                                     # uuid string (obj["id"])
    class_name: str
    inst_color: Tuple[float, float, float]      # (R, G, B) in [0,1]
    bbox_min: Optional[List[float]]
    bbox_max: Optional[List[float]]
    centroid: Optional[List[float]]
    clip_label: Optional[str]
    clip_confidence: float
    num_detections: int
    n_points: int
    is_background: bool

    # 특징
    clip_ft: Optional[np.ndarray] = None        # (1024,) L2-norm
    iggt_repr_ft: Optional[np.ndarray] = None   # (8,)   L2-norm (있을 때만)

    # K-Gaussian (per-object 묶음)
    gaussians: List[Dict[str, Any]] = field(default_factory=list)  # [{mu, Sigma, rgb, w, alpha, ...}, ...]

    # 원본 노드 dict (디버그/추가 필드 접근용)
    raw_node: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AnchorFrameRecord:
    """RGB_D_for_next 의 한 프레임 — sample_idx, 경로, 보이는 객체들."""

    sample_idx: int
    rgb_path: str                               # 절대 경로
    depth_path: Optional[str]                   # 절대 경로 (있을 때)
    masks_path: Optional[str]                   # 절대 경로 npz (있을 때)
    object_indices: List[int]                   # 이 프레임에 보이는 객체들 (canonical idx)
    confidences: List[float]
    image_size: Tuple[int, int]                 # (H, W)
    pose_c2w: Optional[np.ndarray] = None       # (4,4) — RGB_D_for_next/traj.txt 의 해당 row


@dataclass
class BeforeScene:
    """initial scene 전체 통합 컨테이너."""

    scene_name: str
    objects: List[BeforeObject]
    scene_meta: Dict[str, Any]
    anchor_frames: List[AnchorFrameRecord]
    rgbd_dir: str                                # RGB_D_for_next 절대 경로

    # 빠른 lookup
    obj_id_to_internal: Dict[str, int] = field(default_factory=dict)
    obj_index_to_internal: Dict[int, int] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────
def _resolve_single(dir_path: str, suffix: str) -> Optional[str]:
    """``{scene}_<suffix>`` 패턴 파일 1개 찾기. 여러 개면 첫 번째 (정렬 후)."""
    if not os.path.isdir(dir_path):
        return None
    matches = sorted(
        os.path.join(dir_path, f)
        for f in os.listdir(dir_path)
        if f.endswith(suffix)
    )
    return matches[0] if matches else None


def _l2_normalize_row(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = float(np.linalg.norm(x))
    if not np.isfinite(n) or n < eps:
        return x.astype(np.float32, copy=False)
    return (x / n).astype(np.float32, copy=False)


# ─────────────────────────────────────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────────────────────────────────────
def load_before_scene(before_scene_dir: str) -> BeforeScene:
    """``before_scene_dir`` 아래 모든 initial 산출물을 묶어서 BeforeScene 으로 반환."""
    if not os.path.isdir(before_scene_dir):
        raise FileNotFoundError(f"before_scene_dir not found: {before_scene_dir}")

    # ─── nodes.json (객체 리스트는 classified 우선, scene_meta 는 항상 nodes.json) ─
    # classified.json 에는 scene_meta 가 비어있음 → coord_align 정보 손실됨.
    # 따라서 객체 리스트는 classified 에서, scene_meta 는 무조건 nodes.json 에서 로드.
    classified_path = _resolve_single(before_scene_dir, "_nodes_classified.json")
    nodes_path = _resolve_single(before_scene_dir, "_nodes.json")
    if nodes_path is None and classified_path is None:
        raise FileNotFoundError(f"*_nodes(_classified).json not found under {before_scene_dir}")

    # scene_meta 는 항상 _nodes.json (coord_align 정보 보존)
    scene_meta: Dict[str, Any] = {}
    scene_name = "scene"
    if nodes_path is not None:
        with open(nodes_path, "r", encoding="utf-8") as f:
            nodes_full = json.load(f)
        scene_meta = nodes_full.get("scene_meta", {}) or {}
        scene_name = os.path.basename(nodes_path).replace("_nodes.json", "")

    # 객체 리스트는 classified 우선
    objects_source_path = classified_path if classified_path is not None else nodes_path
    with open(objects_source_path, "r", encoding="utf-8") as f:
        objects_payload = json.load(f)
    raw_nodes: List[Dict[str, Any]] = objects_payload.get("objects", [])

    # classified 가 scene_meta 도 가졌으면 (드물지만) 덮어쓰기 안 함 — _nodes.json 의 것 유지
    if not scene_meta and isinstance(objects_payload.get("scene_meta"), dict):
        scene_meta = objects_payload["scene_meta"]

    logger.info(
        f"[before_loader] objects = {os.path.basename(objects_source_path)} ({len(raw_nodes)})"
        f", scene_meta = {os.path.basename(nodes_path) if nodes_path else 'N/A'}"
        f" (coord_align ok? {bool(scene_meta.get('coord_align', {}).get('R_align'))})"
    )

    # ─── clip_features.npy — IGGT 매칭만 쓰므로 load 안 함 ──────────────────
    # (사용자 요청: scene update 는 IGGT feature 만 사용. CLIP 보조도 옵션 X)
    clip_feats: Optional[np.ndarray] = None

    # ─── iggt_repr_features.npy (옵션) ─────────────────────────────────────
    iggt_npy_path = _resolve_single(before_scene_dir, "_iggt_repr_features.npy")
    iggt_repr_feats: Optional[np.ndarray] = None
    if iggt_npy_path is not None and os.path.isfile(iggt_npy_path):
        iggt_repr_feats = np.load(iggt_npy_path)
        if iggt_repr_feats.ndim != 2:
            logger.warning(f"unexpected iggt_repr shape {iggt_repr_feats.shape}; ignoring")
            iggt_repr_feats = None

    # ─── object_repr_meta.json → group by object_index ─────────────────────
    repr_meta_path = _resolve_single(before_scene_dir, "_object_repr_meta.json")
    gaussians_by_obj: Dict[int, List[Dict[str, Any]]] = {}
    if repr_meta_path is not None and os.path.isfile(repr_meta_path):
        with open(repr_meta_path, "r", encoding="utf-8") as f:
            repr_meta = json.load(f)
        for g in repr_meta.get("gaussians", []):
            oi = int(g.get("object_index", -1))
            if oi < 0:
                continue
            gaussians_by_obj.setdefault(oi, []).append(g)
    else:
        logger.warning(f"*_object_repr_meta.json not found under {before_scene_dir}")

    # ─── BeforeObject 빌드 ─────────────────────────────────────────────────
    bg_class_names = {"wall", "ceiling", "floor", "window", "door"}
    objects: List[BeforeObject] = []
    for i, node in enumerate(raw_nodes):
        # canonical index. Phase 10 가 obj["index"] 박아둠. fallback = enumerate i.
        idx = int(node.get("index", i))
        cls_name = str(node.get("class_name") or node.get("clip_label") or "unknown")

        # clip_features.npy / iggt_repr_features.npy 는 PRE-classification (47개) 인덱싱.
        # classified.json 은 그 subset (39개) 이므로 enumerate i 가 아니라 canonical idx
        # 로 가져와야 정렬이 맞음.
        clip_ft: Optional[np.ndarray] = None
        if clip_feats is not None and 0 <= idx < clip_feats.shape[0]:
            v = clip_feats[idx]
            if np.any(v):
                clip_ft = _l2_normalize_row(v.astype(np.float32))

        iggt_ft: Optional[np.ndarray] = None
        if iggt_repr_feats is not None and 0 <= idx < iggt_repr_feats.shape[0]:
            v = iggt_repr_feats[idx]
            if np.any(v):
                iggt_ft = _l2_normalize_row(v.astype(np.float32))

        is_bg = bool(node.get("is_background", False)) or (cls_name.strip().lower() in bg_class_names)

        bo = BeforeObject(
            index=idx,
            id=str(node.get("id", f"obj_{i}")),
            class_name=cls_name,
            inst_color=tuple(node.get("inst_color", [1.0, 1.0, 1.0])),  # type: ignore[arg-type]
            bbox_min=node.get("bbox_min"),
            bbox_max=node.get("bbox_max"),
            centroid=node.get("center"),
            clip_label=node.get("clip_label"),
            clip_confidence=float(node.get("clip_confidence", 0.0) or 0.0),
            num_detections=int(node.get("num_detections", 0) or 0),
            n_points=int(node.get("n_points", 0) or 0),
            is_background=is_bg,
            clip_ft=clip_ft,
            iggt_repr_ft=iggt_ft,
            gaussians=gaussians_by_obj.get(idx, []),
            raw_node=node,
        )
        objects.append(bo)

    # ─── anchor frames (RGB_D_for_next) ────────────────────────────────────
    rgbd_dir = os.path.join(before_scene_dir, "RGB_D_for_next")
    anchor_frames = _load_anchor_frames(rgbd_dir)

    # lookups
    obj_id_to_internal = {o.id: i for i, o in enumerate(objects)}
    obj_index_to_internal = {o.index: i for i, o in enumerate(objects)}

    logger.info(
        f"[before_loader] scene='{scene_name}': objects={len(objects)} "
        f"(with_clip={sum(1 for o in objects if o.clip_ft is not None)}, "
        f"with_iggt_repr={sum(1 for o in objects if o.iggt_repr_ft is not None)}, "
        f"with_gaussians={sum(1 for o in objects if o.gaussians)}, "
        f"is_bg={sum(1 for o in objects if o.is_background)}) | "
        f"anchor_frames={len(anchor_frames)}"
    )

    return BeforeScene(
        scene_name=scene_name,
        objects=objects,
        scene_meta=scene_meta,
        anchor_frames=anchor_frames,
        rgbd_dir=rgbd_dir,
        obj_id_to_internal=obj_id_to_internal,
        obj_index_to_internal=obj_index_to_internal,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Anchor frames (RGB_D_for_next/)
# ─────────────────────────────────────────────────────────────────────────────
def _load_anchor_frames(rgbd_dir: str) -> List[AnchorFrameRecord]:
    """RGB_D_for_next 의 모든 frame 을 AnchorFrameRecord 로 만든다.

    anchor_selector 가 그 중에서 M장을 골라준다 (별도 모듈).
    """
    if not os.path.isdir(rgbd_dir):
        logger.warning(f"[before_loader] RGB_D_for_next not found: {rgbd_dir}")
        return []

    index_path = os.path.join(rgbd_dir, "frame_object_index.json")
    if not os.path.isfile(index_path):
        logger.warning(
            f"[before_loader] frame_object_index.json missing — Phase 10.5 not run? "
            f"({index_path})"
        )
        return []
    with open(index_path, "r", encoding="utf-8") as f:
        idx_payload = json.load(f)

    # traj 로드 (있으면)
    traj_path = os.path.join(rgbd_dir, "traj.txt")
    poses: Optional[np.ndarray] = None
    if os.path.isfile(traj_path):
        rows: List[np.ndarray] = []
        with open(traj_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                values = np.fromstring(line, sep=" ", dtype=np.float64)
                if values.size != 16:
                    rows.append(np.eye(4))
                else:
                    rows.append(values.reshape(4, 4))
        if rows:
            poses = np.stack(rows, axis=0)

    # frames_meta.json — sample_idx → row order in traj.txt 매칭
    fm_path = os.path.join(rgbd_dir, "frames_meta.json")
    sample_to_pose_row: Dict[int, int] = {}
    if os.path.isfile(fm_path) and poses is not None:
        with open(fm_path, "r", encoding="utf-8") as f:
            fm = json.load(f)
        for row_i, row in enumerate(fm.get("frames", [])):
            sample_to_pose_row[int(row["sample_idx"])] = row_i

    records: List[AnchorFrameRecord] = []
    for row in idx_payload.get("frames", []):
        sample_idx = int(row["sample_idx"])
        rgb_name = row.get("rgb")
        depth_name = row.get("depth")
        masks_rel = row.get("masks_file")
        size_yx = row.get("image_size", [0, 0])
        H_, W_ = int(size_yx[0]), int(size_yx[1])

        rgb_path = os.path.join(rgbd_dir, rgb_name) if rgb_name else ""
        depth_path = os.path.join(rgbd_dir, depth_name) if depth_name else None
        masks_path = os.path.join(rgbd_dir, masks_rel) if masks_rel else None

        pose = None
        if poses is not None and sample_idx in sample_to_pose_row:
            pose = poses[sample_to_pose_row[sample_idx]].astype(np.float64)

        records.append(AnchorFrameRecord(
            sample_idx=sample_idx,
            rgb_path=rgb_path,
            depth_path=depth_path,
            masks_path=masks_path,
            object_indices=[int(x) for x in row.get("object_indices", []) or []],
            confidences=[float(x) for x in row.get("confidences", []) or []],
            image_size=(H_, W_),
            pose_c2w=pose,
        ))
    return records


def load_frame_masks(anchor: AnchorFrameRecord) -> Dict[int, np.ndarray]:
    """한 anchor frame 의 npz → ``{object_index: bool (H, W) mask}`` 로 펼친다."""
    if not anchor.masks_path or not os.path.isfile(anchor.masks_path):
        return {}
    npz = np.load(anchor.masks_path)
    out: Dict[int, np.ndarray] = {}
    for k in npz.files:
        # key pattern: "obj_{index:04d}"
        try:
            obj_idx = int(k.split("_", 1)[1])
        except Exception:
            continue
        out[obj_idx] = np.asarray(npz[k], dtype=bool)
    return out
