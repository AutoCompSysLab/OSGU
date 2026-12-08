"""Post-process for global appeared 객체: consec confirm + filter + spatial-only merge.

cross-chunk 단계 후 한 번만 호출. semantic merge 는 spatial only (CLIP feat 가
appeared 에 아직 없을 수 있고, IGGT 는 cross-chunk 라서 신뢰 못 함 → bbox+pcd 만).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from . import track
from .config import SUConfig
from .created_chunk_merge import _bbox_gap, _merge_into, _pcd_aabb, _spatial_overlap

logger = logging.getLogger(__name__)


def confirm_consec(objs: List[Dict[str, Any]], su_cfg: SUConfig) -> List[Dict[str, Any]]:
    kept = track.prune_by_consecutive(
        objs,
        min_consecutive_frames=int(su_cfg.min_consecutive_frames),
        min_total_detections=int(su_cfg.min_total_detections),
        max_gap=int(getattr(su_cfg, "consecutive_obs_gap", 1)),
    )
    logger.info(f"[final_post] consec confirm: {len(objs)} → {len(kept)}")
    return kept


def filter_by_points_detections(objs: List[Dict[str, Any]], su_cfg: SUConfig) -> List[Dict[str, Any]]:
    out = []
    for o in objs:
        n_pts = int(o.get("n_points", 0) or 0)
        n_det = int(o.get("num_detections", 0) or 0)
        if n_pts < int(su_cfg.min_points_threshold):
            continue
        if n_det < 1:
            continue
        out.append(o)
    logger.info(f"[final_post] filter: {len(objs)} → {len(out)}")
    return out


def spatial_final_merge(objs: List[Dict[str, Any]], su_cfg: SUConfig) -> List[Dict[str, Any]]:
    """최종 한 번 더 spatial overlap merge — appeared 끼리 중복 정리."""
    if not objs:
        return []
    out: List[Dict[str, Any]] = []
    overlap_thresh = float(su_cfg.final_merge_overlap_thresh)
    overlap_dist   = float(su_cfg.final_merge_overlap_dist)
    gap_margin     = float(su_cfg.final_merge_bbox_gap_margin)

    for c_obj in objs:
        c_pcd = c_obj.get("pcd")
        if c_pcd is None or len(c_pcd.points) == 0:
            continue
        c_pts = np.asarray(c_pcd.points)
        c_bbox = c_obj.get("bbox") or _pcd_aabb(c_pcd)

        matched_gi = -1
        for gi, g_obj in enumerate(out):
            g_pcd = g_obj.get("pcd")
            if g_pcd is None or len(g_pcd.points) == 0:
                continue
            g_bbox = g_obj.get("bbox") or _pcd_aabb(g_pcd)
            if _bbox_gap(c_bbox, g_bbox) > gap_margin:
                continue
            tree_g = cKDTree(np.asarray(g_pcd.points))
            ov_c = _spatial_overlap(c_pts, tree_g, overlap_dist)
            if ov_c >= overlap_thresh:
                matched_gi = gi
                break
            tree_c = cKDTree(c_pts)
            ov_g = _spatial_overlap(np.asarray(g_pcd.points), tree_c, overlap_dist)
            if ov_g >= overlap_thresh:
                matched_gi = gi
                break

        if matched_gi >= 0:
            _merge_into(out[matched_gi], c_obj)
        else:
            out.append(c_obj)
    logger.info(f"[final_post] spatial final merge: {len(objs)} → {len(out)}")
    return out


def finalize_class_label(objs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """class_history(=누적된 (class, conf) 리스트)로부터 conf-weighted 다수결로
    최종 class_name 확정. class_history 가 없는 객체는 그대로 둠."""
    from collections import defaultdict
    for o in objs:
        hist = o.get("class_history", []) or []
        if not hist:
            continue
        scores: Dict[str, float] = defaultdict(float)
        counts: Dict[str, int]   = defaultdict(int)
        for item in hist:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                cls, conf = str(item[0]), float(item[1])
            else:
                cls, conf = str(item), 1.0
            scores[cls] += conf
            counts[cls] += 1
        # conf 합 최대 → tie-break: count 최대 → tie-break: 이름 사전순
        winner = max(scores.keys(), key=lambda k: (scores[k], counts[k], -ord(k[0]) if k else 0))
        o["class_name"] = winner
        o["class_vote_scores"] = dict(scores)  # 진단용
        o["class_vote_counts"] = dict(counts)
    return objs


def run_final_post(objs: List[Dict[str, Any]], su_cfg: SUConfig) -> List[Dict[str, Any]]:
    """후처리 한 번에. 다수결 class 확정 → consec → points → spatial merge."""
    z = finalize_class_label(objs)
    a = confirm_consec(z, su_cfg)
    b = filter_by_points_detections(a, su_cfg)
    c = spatial_final_merge(b, su_cfg)
    return c
