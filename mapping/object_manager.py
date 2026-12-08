"""
mapping/object_manager.py
=========================
Object 자료구조 생성, 병합, 필터링, 중복 제거.

Object Dict 구조
-----------------
{
    "id":             uuid4(),             # multi-view consistent ID
    "pcd":            o3d.PointCloud,       # 3D 포인트 클라우드
    "bbox":           o3d.AABB | None,      # 바운딩 박스
    "iggt_ft":        Tensor (D,),         # 대표 instance feature
    "class_name":     str,                 # YOLO 클래스명 (참고용)
    "class_id":       List[int],           # 관측별 class id 이력
    "conf":           List[float],         # 관측별 confidence 이력
    "num_detections": int,                 # 총 관측 횟수
    "n_points":       int,                 # 포인트 수
    "frame_indices":  List[int],           # 관측된 프레임 번호들
    "inst_color":     ndarray (3,),        # 시각화용 고유 색상
}
"""

import logging
import uuid
from collections import Counter
from typing import Dict, List

import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .pcd_utils import get_bbox, process_pcd

logger = logging.getLogger(__name__)

CLASS_CONF_THRESH = 0.3  # 이 이하 confidence의 라벨은 무시


def _bbox_gap(obj_a: Dict, obj_b: Dict) -> float:
    bbox_a = obj_a.get("bbox")
    bbox_b = obj_b.get("bbox")
    if bbox_a is None or bbox_b is None:
        return 0.0
    a_min, a_max = np.asarray(bbox_a.min_bound), np.asarray(bbox_a.max_bound)
    b_min, b_max = np.asarray(bbox_b.min_bound), np.asarray(bbox_b.max_bound)
    gap = np.maximum(0.0, np.maximum(b_min - a_max, a_min - b_max))
    return float(np.linalg.norm(gap))


def _get_class_name(
    class_ids: list,
    confs: list,
    classes: list,
) -> str:
    """confidence 기준 필터 후 최다 빈도 라벨 반환. 없으면 'none'."""
    filtered = [
        cid for cid, c in zip(class_ids, confs)
        if c >= CLASS_CONF_THRESH
    ]
    if not filtered:
        return "none"
    most_common_id = Counter(filtered).most_common(1)[0][0]
    if most_common_id < len(classes):
        return classes[most_common_id]
    return "none"


def create_detection(
    pcd: o3d.geometry.PointCloud,
    iggt_ft: torch.Tensor,
    class_name: str,
    class_id: int,
    confidence: float,
    frame_idx: int,
    voxel_size: float,
    dbscan_remove_noise: bool = True,
    dbscan_eps: float = 0.1,
    dbscan_min_points: int = 10,
) -> Dict:
    """
    단일 detection → Object Dict 생성.

    PCD를 voxel downsample + DBSCAN 후 bbox 계산.
    """
    pcd = process_pcd(pcd, voxel_size, dbscan_remove_noise, dbscan_eps, dbscan_min_points)

    bbox = get_bbox(pcd)

    # min volume filter: bbox 부피가 거의 0이면 None 반환
    if bbox is not None and bbox.volume() < 1e-6:
        return None

    return {
        "id": uuid.uuid4(),
        "pcd": pcd,
        "bbox": bbox,
        "iggt_ft": iggt_ft,
        "class_name": class_name if confidence >= CLASS_CONF_THRESH else "none",
        "class_id": [class_id],
        "conf": [confidence],
        "num_detections": 1,
        "n_points": len(pcd.points),
        "frame_indices": [frame_idx],
        "inst_color": np.random.rand(3),
    }


def _cap_points(pcd: o3d.geometry.PointCloud, max_points: int) -> o3d.geometry.PointCloud:
    """포인트 수가 max_points 초과 시 균등 간격으로 솎아냄."""
    n = len(pcd.points)
    if max_points <= 0 or n <= max_points:
        return pcd
    factor = max(1, n // max_points)
    pts = np.asarray(pcd.points)[::factor]
    cols = np.asarray(pcd.colors)[::factor] if pcd.has_colors() else None
    new_pcd = o3d.geometry.PointCloud()
    new_pcd.points = o3d.utility.Vector3dVector(pts)
    if cols is not None:
        new_pcd.colors = o3d.utility.Vector3dVector(cols)
    return new_pcd


def merge_into(
    obj: Dict,
    det: Dict,
    voxel_size: float,
    dbscan_remove_noise: bool = True,
    dbscan_eps: float = 0.1,
    dbscan_min_points: int = 10,
    classes: list = None,
    max_points: int = 5000,
    cap_on_merge: bool = True,
) -> Dict:
    """
    Detection을 기존 object에 병합 (concept-graph 방식).

    병합 규칙
    ---------
    iggt_ft : weighted average → L2 normalize
    pcd     : union → voxel downsample → DBSCAN
    bbox    : 재계산
    id      : obj.id 유지 (multi-view consistency)
    cap_on_merge : False면 merge 시 cap 안 함 (concept-graphs 방식, v5용)
    """
    n_obj = obj["num_detections"]
    n_det = det["num_detections"]

    # Feature: weighted average + normalize
    obj["iggt_ft"] = F.normalize(
        (obj["iggt_ft"] * n_obj + det["iggt_ft"] * n_det) / (n_obj + n_det),
        dim=0,
    )

    # Point cloud: union → process (→ cap if enabled)
    obj["pcd"] += det["pcd"]
    obj["pcd"] = process_pcd(
        obj["pcd"], voxel_size, dbscan_remove_noise, dbscan_eps, dbscan_min_points,
    )
    if cap_on_merge:
        obj["pcd"] = _cap_points(obj["pcd"], max_points)

    # Bbox: recompute
    obj["bbox"] = get_bbox(obj["pcd"])

    # Metadata: extend
    obj["num_detections"] = n_obj + n_det
    obj["class_id"].extend(det["class_id"])
    obj["conf"].extend(det["conf"])
    obj["frame_indices"].extend(det["frame_indices"])
    obj["n_points"] = len(obj["pcd"].points)

    # class_name: confidence 기준 필터 후 최다 빈도 라벨
    if classes is not None:
        obj["class_name"] = _get_class_name(obj["class_id"], obj["conf"], classes)

    return obj


def filter_objects(
    objects: List[Dict],
    min_points: int = 0,
    min_detections: int = 3,
) -> List[Dict]:
    """포인트 수, 관측 횟수 기준 필터링."""
    before = len(objects)
    result = [
        obj for obj in objects
        if obj["n_points"] >= min_points and obj["num_detections"] >= min_detections
    ]
    removed = before - len(result)
    if removed > 0:
        logger.info(f"filter_objects: {before} → {len(result)} (removed {removed})")
    return result


def merge_duplicates(
    objects: List[Dict],
    voxel_size: float,
    overlap_thresh: float = 0.5,
    visual_sim_thresh: float = 0.6,
    dbscan_remove_noise: bool = True,
    dbscan_eps: float = 0.1,
    dbscan_min_points: int = 10,
    classes: list = None,
    cap_on_merge: bool = True,
    overlap_dist_thresh: float = 0.025,
    bbox_gap_margin: float = 0.05,
) -> List[Dict]:
    """
    중복 객체 병합: visual similarity 먼저 → overlap 확인.

    1. IGGT feature cosine similarity 계산 (행렬곱, 빠름)
    2. visual sim 통과한 쌍만 cKDTree overlap 계산 (느림)
    3. 둘 다 임계값 초과 → 병합

    Parameters
    ----------
    objects             : 현재 객체 리스트
    voxel_size          : (legacy, 미사용 — overlap_dist_thresh로 대체)
    overlap_thresh      : overlap 임계값
    visual_sim_thresh   : visual similarity 임계값
    overlap_dist_thresh : "같은 위치" 판정 거리(m). 기본 0.025 = v7_1 backward compat
    bbox_gap_margin     : bbox가 안 겹쳐도 이 거리 이내면 후보로 유지
    """
    if len(objects) <= 1:
        return objects, {}

    N = len(objects)

    # ── 1. Pairwise visual similarity 먼저 (빠름) ──
    fts = torch.stack([o["iggt_ft"] for o in objects])  # (N, D)
    vis_sim = (fts @ fts.T).numpy()  # cosine sim (features already L2-normalized)

    # ── 2. visual sim 통과한 쌍만 cKDTree overlap 계산 ──
    trees = {}  # lazy build: 필요한 object만 tree 생성
    overlap = np.zeros((N, N))

    for i in range(N):
        for j in range(i + 1, N):
            if vis_sim[i, j] < visual_sim_thresh:
                continue
            if _bbox_gap(objects[i], objects[j]) > bbox_gap_margin:
                continue

            # lazy tree build
            if i not in trees:
                pts = np.asarray(objects[i]["pcd"].points)
                trees[i] = cKDTree(pts) if len(pts) > 0 else None
            if j not in trees:
                pts = np.asarray(objects[j]["pcd"].points)
                trees[j] = cKDTree(pts) if len(pts) > 0 else None

            if trees[i] is None or trees[j] is None:
                continue

            pts_i_len = len(objects[i]["pcd"].points)
            pts_j = np.asarray(objects[j]["pcd"].points)
            pts_j_len = len(pts_j)
            dists, _ = trees[i].query(pts_j)
            close_count = int((dists < overlap_dist_thresh).sum())
            overlap[i, j] = close_count / max(pts_j_len, 1)
            overlap[j, i] = close_count / max(pts_i_len, 1)

    # FAISS 버전 (전환 시 위 cKDTree 블록 주석 처리 후 아래 해제)
    # import faiss
    # indices = {}
    # overlap = np.zeros((N, N))
    # dist_thresh_sq = (voxel_size * 2) ** 2
    # for i in range(N):
    #     for j in range(i + 1, N):
    #         if vis_sim[i, j] < visual_sim_thresh:
    #             continue
    #         if i not in indices:
    #             pts = np.asarray(objects[i]["pcd"].points, dtype=np.float32)
    #             idx = faiss.IndexFlatL2(3); idx.add(pts) if len(pts) > 0 else None
    #             indices[i] = idx if len(pts) > 0 else None
    #         if j not in indices:
    #             pts = np.asarray(objects[j]["pcd"].points, dtype=np.float32)
    #             idx = faiss.IndexFlatL2(3); idx.add(pts) if len(pts) > 0 else None
    #             indices[j] = idx if len(pts) > 0 else None
    #         if indices[i] is None or indices[j] is None:
    #             continue
    #         pts_j = np.asarray(objects[j]["pcd"].points, dtype=np.float32)
    #         D, _ = indices[i].search(pts_j, 1)
    #         close_count = int((D[:, 0] < dist_thresh_sq).sum())
    #         overlap[i, j] = close_count / max(len(pts_j), 1)
    #         overlap[j, i] = close_count / max(len(objects[i]["pcd"].points), 1)

    # ── 3. Greedy merge ──
    merged_flags = [False] * N
    dup_id_mapping = {}  # {흡수된 ID → 살아남은 ID}
    for i in range(N):
        if merged_flags[i]:
            continue
        for j in range(i + 1, N):
            if merged_flags[j]:
                continue
            if vis_sim[i, j] >= visual_sim_thresh:
                if (overlap[i, j] >= overlap_thresh or overlap[j, i] >= overlap_thresh):
                    absorbed_id = objects[j]["id"]
                    surviving_id = objects[i]["id"]
                    objects[i] = merge_into(
                        objects[i], objects[j],
                        voxel_size, dbscan_remove_noise, dbscan_eps, dbscan_min_points,
                        classes, cap_on_merge=cap_on_merge,
                    )
                    merged_flags[j] = True
                    dup_id_mapping[absorbed_id] = surviving_id

    before = N
    result = [obj for obj, m in zip(objects, merged_flags) if not m]
    removed = before - len(result)
    if removed > 0:
        logger.info(f"merge_duplicates: {before} → {len(result)} (merged {removed})")
    return result, dup_id_mapping
