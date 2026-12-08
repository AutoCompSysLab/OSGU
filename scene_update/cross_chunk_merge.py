"""Cross-chunk merge — 모든 chunk 의 chunk-local created 들을 한 번에 global 로 승격.

**spatial only**: IGGT feat 은 chunk 간 reference 가 달라 비교 불가 →
공간 중첩 + bbox gap 으로만 판단. SGGT v7_8 의 ``V7_8_CROSS_EDGE_*`` 정책 그대로.

사용자 정정 사항 반영:
- per-chunk 즉시 global 승격 X
- 모든 chunk 끝난 다음 한 번에 cross-chunk merge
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


def promote_chunk_locals_to_global(
    chunk_locals_pool: List[List[Dict[str, Any]]],
    *,
    su_cfg: SUConfig,
) -> List[Dict[str, Any]]:
    """모든 chunk-local 리스트를 flatten + spatial-only cross-chunk merge → global list."""
    # flatten
    flat: List[Dict[str, Any]] = []
    for ci, locals_ in enumerate(chunk_locals_pool):
        for o in locals_:
            o.setdefault("src_chunk", ci)
            flat.append(o)

    if not flat:
        return []

    global_list: List[Dict[str, Any]] = []
    overlap_thresh = float(su_cfg.cross_chunk_overlap_thresh)
    overlap_dist   = float(su_cfg.cross_chunk_overlap_dist)
    gap_margin     = float(su_cfg.cross_chunk_bbox_gap_margin)

    for c_obj in flat:
        c_pcd = c_obj.get("pcd")
        if c_pcd is None or len(c_pcd.points) == 0:
            continue
        c_pts = np.asarray(c_pcd.points)
        c_bbox = c_obj.get("bbox") or _pcd_aabb(c_pcd)

        matched_gi = -1
        for gi, g_obj in enumerate(global_list):
            g_pcd = g_obj.get("pcd")
            if g_pcd is None or len(g_pcd.points) == 0:
                continue
            g_bbox = g_obj.get("bbox") or _pcd_aabb(g_pcd)
            if _bbox_gap(c_bbox, g_bbox) > gap_margin:
                continue
            tree = cKDTree(np.asarray(g_pcd.points))
            ov_c = _spatial_overlap(c_pts, tree, overlap_dist)
            if ov_c >= overlap_thresh:
                matched_gi = gi
                break
            # 대칭 검사: g_obj 도 c_pcd 에 충분히 들어있나
            tree_c = cKDTree(c_pts)
            ov_g = _spatial_overlap(np.asarray(g_pcd.points), tree_c, overlap_dist)
            if ov_g >= overlap_thresh:
                matched_gi = gi
                break

        if matched_gi >= 0:
            _merge_into(global_list[matched_gi], c_obj)
        else:
            global_list.append(c_obj)

    logger.info(
        f"[cross_chunk] flat_in={len(flat)} → global_out={len(global_list)} "
        f"(merged={len(flat) - len(global_list)})"
    )
    return global_list
