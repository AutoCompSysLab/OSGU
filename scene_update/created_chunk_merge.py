"""Within-chunk created object accumulation.

매 new frame 의 created detection 을 chunk-local 3D 객체 리스트에 누적/병합.
판정 기준 (SGGT v7_8 LOCAL_DUP 그대로):

- spatial overlap ≥ ``local_dup_overlap_thresh`` (within ``overlap_dist`` m)
- IGGT cosine sim ≥ ``local_dup_visual_thresh``  (chunk-local, 같은 forward 라 OK)
- bbox gap     ≤ ``local_dup_bbox_gap_margin``    (AABB strict + margin)

세 가지 통과한 chunk-local 객체에 merge_into 패턴으로 흡수, 아니면 새 객체 append.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from . import track
from .config import SUConfig

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers (SGGT v7_8 식)
# ─────────────────────────────────────────────────────────────────────────────
def _pcd_aabb(pcd: o3d.geometry.PointCloud) -> Optional[o3d.geometry.AxisAlignedBoundingBox]:
    if pcd is None or len(pcd.points) == 0:
        return None
    return pcd.get_axis_aligned_bounding_box()


def _bbox_gap(a: o3d.geometry.AxisAlignedBoundingBox,
              b: o3d.geometry.AxisAlignedBoundingBox) -> float:
    if a is None or b is None:
        return float("inf")
    amin, amax = np.asarray(a.min_bound), np.asarray(a.max_bound)
    bmin, bmax = np.asarray(b.min_bound), np.asarray(b.max_bound)
    gap = np.maximum(0.0, np.maximum(amin - bmax, bmin - amax))
    return float(np.linalg.norm(gap))


def _bbox_overlap(a: o3d.geometry.AxisAlignedBoundingBox,
                  b: o3d.geometry.AxisAlignedBoundingBox) -> bool:
    """AABB 가 조금이라도 겹치면 True (for_crop 의 _check_bbox_overlap 과 동일).
    bbox_gap 기반 거리 게이트 대신 사용 — threshold 불필요한 binary 체크."""
    if a is None or b is None:
        return True
    amin, amax = np.asarray(a.min_bound), np.asarray(a.max_bound)
    bmin, bmax = np.asarray(b.min_bound), np.asarray(b.max_bound)
    if np.any(amin > bmax) or np.any(bmin > amax):
        return False
    return True


def _spatial_overlap(
    pts_a: np.ndarray,
    tree_b: cKDTree,
    overlap_dist: float,
) -> float:
    if pts_a is None or pts_a.shape[0] == 0:
        return 0.0
    d, _ = tree_b.query(pts_a, k=1, distance_upper_bound=float(overlap_dist))
    n_close = int(np.isfinite(d).sum())
    return float(n_close / max(pts_a.shape[0], 1))


# ─────────────────────────────────────────────────────────────────────────────
# Object helpers
# ─────────────────────────────────────────────────────────────────────────────
def _make_new_chunk_object(
    *,
    det_idx: int,
    class_name: str,
    confidence: float,
    pcd: o3d.geometry.PointCloud,
    iggt_feat: Optional[np.ndarray],
    frame_idx: int,
    chunk_idx: int,
    obs_idx: Optional[int] = None,
    inst_color: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, Any]:
    if inst_color is None:
        rng = np.random.default_rng(abs(hash((chunk_idx, det_idx, frame_idx))) & 0xFFFFFFFF)
        inst_color = tuple(rng.random(3).tolist())  # type: ignore[assignment]
    obj: Dict[str, Any] = {
        "id":             str(uuid.uuid4().hex),
        "class_name":     str(class_name),
        "confidence":     float(confidence),
        "pcd":            pcd,
        "bbox":           _pcd_aabb(pcd),
        "n_points":       int(len(pcd.points)) if pcd is not None else 0,
        "num_detections": 1,
        "iggt_feat":      None if iggt_feat is None else np.asarray(iggt_feat, dtype=np.float32),
        "inst_color":     np.asarray(inst_color, dtype=np.float32),
        "frame_indices":  [int(frame_idx)],
        "src_chunk":      int(chunk_idx),
        "captions":       [],
        "class_id":       -1,
        # 다수결 라벨용: 이 객체로 누적된 모든 detection 의 class+conf 기록.
        # 최종 finalize 시 conf-weighted 최빈 class 로 class_name 설정.
        "class_history":  [(str(class_name), float(confidence))],
    }
    track.cd_track_init(obj, frame_idx, obs_idx=obs_idx)
    return obj


def _merge_into(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    """SGGT-style merge: concat pcd + voxel_down_sample + 평균 iggt feat + meta union."""
    a_pcd = dst.get("pcd")
    b_pcd = src.get("pcd")
    if a_pcd is None:
        dst["pcd"] = b_pcd
    elif b_pcd is not None:
        merged = o3d.geometry.PointCloud()
        merged.points = o3d.utility.Vector3dVector(
            np.vstack([np.asarray(a_pcd.points), np.asarray(b_pcd.points)])
        )
        if len(a_pcd.colors) > 0 and len(b_pcd.colors) > 0:
            merged.colors = o3d.utility.Vector3dVector(
                np.vstack([np.asarray(a_pcd.colors), np.asarray(b_pcd.colors)])
            )
        dst["pcd"] = merged

    if dst.get("pcd") is not None:
        dst["bbox"] = _pcd_aabb(dst["pcd"])
        dst["n_points"] = int(len(dst["pcd"].points))

    dst["num_detections"] = int(dst.get("num_detections", 1)) + int(src.get("num_detections", 1))

    # IGGT feat 평균 (둘 다 L2-norm 이라 평균 후 다시 L2)
    a_ft = dst.get("iggt_feat")
    b_ft = src.get("iggt_feat")
    if a_ft is not None and b_ft is not None:
        n_a = int(dst.get("num_detections", 1))
        a = np.asarray(a_ft, dtype=np.float32)
        b = np.asarray(b_ft, dtype=np.float32)
        avg = a * (max(n_a - 1, 1) / max(n_a, 1)) + b / max(n_a, 1)
        norm = float(np.linalg.norm(avg))
        if norm > 1e-8:
            avg = avg / norm
        dst["iggt_feat"] = avg.astype(np.float32)
    elif b_ft is not None:
        dst["iggt_feat"] = b_ft

    # frame indices + tracks
    fi_a = dst.get("frame_indices", []) or []
    fi_b = src.get("frame_indices", []) or []
    dst["frame_indices"] = sorted({int(x) for x in (fi_a + fi_b)})
    track.merge_tracks(dst, src)

    # 다수결 라벨용 — class_history 합치기 (finalize 는 final_post 에서)
    a_hist = dst.get("class_history", []) or []
    b_hist = src.get("class_history", []) or []
    dst["class_history"] = list(a_hist) + list(b_hist)

    if "class_name" not in dst or not dst["class_name"]:
        dst["class_name"] = src.get("class_name", "unknown")


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def add_detections_to_chunk_locals(
    *,
    chunk_local_created: List[Dict[str, Any]],
    created_det_indices: List[int],
    gobs: Dict[str, Any],
    world_points: np.ndarray,
    depth: np.ndarray,
    image_rgb: np.ndarray,
    frame_idx: int,
    chunk_idx: int,
    obs_idx: Optional[int] = None,
    su_cfg: SUConfig,
    voxel_size: float,
) -> int:
    """gobs 안에서 created_det_indices 만 골라 chunk-local 객체에 누적/병합.

    Returns
    -------
    추가/병합된 detection 개수.
    """
    from mapping.pcd_utils import create_masked_pcd, process_pcd

    def _pick(d, *keys):
        for k in keys:
            v = d.get(k, None)
            if v is None:
                continue
            try:
                if hasattr(v, "__len__") and len(v) == 0:
                    continue
            except Exception:
                pass
            return v
        return None

    masks       = _pick(gobs, "masks", "mask")
    confs       = _pick(gobs, "confidences", "confidence")
    iggt_feats  = gobs.get("iggt_feats", None)
    class_ids   = _pick(gobs, "class_ids", "class_id")
    classes_arr = _pick(gobs, "class_names", "classes")

    if masks is None:
        return 0

    n_det = len(masks) if masks is not None else 0

    def _cls(i: int) -> str:
        if classes_arr is not None:
            if len(classes_arr) == n_det and i < len(classes_arr):
                return str(classes_arr[i])
            if class_ids is not None and i < len(class_ids):
                cid = int(class_ids[i])
                if 0 <= cid < len(classes_arr):
                    return str(classes_arr[cid])
            if i < len(classes_arr):
                return str(classes_arr[i])
        if class_ids is not None and i < len(class_ids):
            return str(int(class_ids[i]))
        return "unknown"

    added = 0
    for di in created_det_indices:
        di = int(di)
        if di >= len(masks):
            continue
        m = masks[di]
        if m is None:
            continue

        pcd = create_masked_pcd(world_points, depth, m, image_rgb)
        if pcd is None or len(pcd.points) < su_cfg.min_points_threshold:
            continue
        try:
            # 마스크는 runner 의 denoise_mask 로 이미 정제됨 → 여기선 DBSCAN 안 함
            # (denoise 1회 원칙). voxel downsample 만 적용.
            pcd = process_pcd(
                pcd,
                voxel_size=float(voxel_size),
                dbscan_remove_noise=False,
                dbscan_eps=float(su_cfg.dbscan_eps),
                dbscan_min_points=int(su_cfg.dbscan_min_points),
            )
        except Exception:
            pass
        if pcd is None or len(pcd.points) < su_cfg.min_points_threshold:
            continue

        det_feat = iggt_feats[di] if (iggt_feats is not None and di < len(iggt_feats)) else None
        det_class = _cls(di)
        det_conf = float(confs[di]) if confs is not None and di < len(confs) else 0.0

        # chunk-local 기존 객체와 비교
        det_pts = np.asarray(pcd.points)
        det_bbox = _pcd_aabb(pcd)

        matched_idx = -1
        for ci, c_obj in enumerate(chunk_local_created):
            c_pcd = c_obj.get("pcd")
            if c_pcd is None or len(c_pcd.points) == 0:
                continue
            # IGGT sim
            if det_feat is not None and c_obj.get("iggt_feat") is not None:
                sim = float(np.dot(
                    np.asarray(det_feat, dtype=np.float32).reshape(-1),
                    np.asarray(c_obj["iggt_feat"], dtype=np.float32).reshape(-1),
                ))
                if sim < float(su_cfg.local_dup_visual_thresh):
                    continue
            # bbox 1차 컷 — AABB 가 조금이라도 겹쳐야 spatial overlap 테스트 진행.
            # 떨어진 쌍에 대한 compute 절감용. (이전 bbox_gap margin 방식 대체)
            c_bbox = c_obj.get("bbox") or _pcd_aabb(c_pcd)
            if not _bbox_overlap(det_bbox, c_bbox):
                continue
            # spatial overlap
            tree_c = cKDTree(np.asarray(c_pcd.points))
            ov = _spatial_overlap(det_pts, tree_c, float(su_cfg.local_dup_overlap_dist))
            if ov < float(su_cfg.local_dup_overlap_thresh):
                continue
            matched_idx = ci
            break

        if matched_idx >= 0:
            tmp = _make_new_chunk_object(
                det_idx=di, class_name=det_class, confidence=det_conf,
                pcd=pcd, iggt_feat=det_feat,
                frame_idx=frame_idx, chunk_idx=chunk_idx, obs_idx=obs_idx,
            )
            _merge_into(chunk_local_created[matched_idx], tmp)
            track.cd_track_hit(chunk_local_created[matched_idx], frame_idx, obs_idx=obs_idx)
        else:
            chunk_local_created.append(_make_new_chunk_object(
                det_idx=di, class_name=det_class, confidence=det_conf,
                pcd=pcd, iggt_feat=det_feat,
                frame_idx=frame_idx, chunk_idx=chunk_idx, obs_idx=obs_idx,
            ))
        added += 1
    return added
