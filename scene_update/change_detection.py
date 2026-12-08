"""Per-frame change detection — concept-graphs ``final_change_detection.py`` 의
``clip_center_cd_per_frame`` 을 IGGT 로 치환 + score fusion.

매칭 흐름:
  1. **IGGT cosine gating** (top-K + sim ≥ τ_iggt_sim)  ← CLIP 자리에 IGGT (8-d)
  2. **K-Gaussian μ KDTree 거리** (per-object)
  3. **score fusion**: ``score = w_d·(d/τ_match) + w_s·(1 − sim)``
     - ``score ≤ τ_score_match`` → matched (alive)
     - 후보 다 거부되거나 거리 ``> τ_new`` → created

배경 클래스 (wall/ceiling/floor/window/door) 는 CD 에서 제외.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .before_cache import BeforeCache
from .config import SUConfig
from .projection import mask_center_pixel, project_center_pixel_to_world

logger = logging.getLogger(__name__)


def _pick(d: Dict[str, Any], *keys: str) -> Any:
    """numpy-safe 'first non-None' lookup. ``or`` 는 array truthiness 에러나기 때문."""
    for k in keys:
        v = d.get(k, None)
        if v is None:
            continue
        # numpy 빈배열 / 길이0 도 None 처리
        try:
            if hasattr(v, "__len__") and len(v) == 0:
                continue
        except Exception:
            pass
        return v
    return None


@dataclass
class FrameCDResult:
    frame_idx: int
    num_masks: int
    created_labels: List[str]
    created_det_indices: List[int]
    matched_object_internals: List[int]              # internal idx (BeforeCache 의 index)
    matched_object_indices:   List[int]              # canonical idx (nodes.json)
    matched_records: List[Dict[str, Any]]            # 디버그용 per-match info
    debug_per_det: List[Dict[str, Any]] = field(default_factory=list)  # ★ 디버그: per-det sim/dist


def denoise_mask(
    mask: np.ndarray, world_points: np.ndarray,
    dbscan_eps: float = 0.1, dbscan_min_points: int = 10, min_points: int = 16,
    voxel_size: float = 0.01,
) -> np.ndarray:
    """detection 마스크를 3D 로 투영 → (voxel-bin → DBSCAN) → 가장 큰 cluster 의
    픽셀만 남긴 **cleaned 2D mask** 반환.

    마스크가 바닥/배경으로 새서(bleed) 생긴 흩어진 픽셀을 noise 로 제거한다.
    SGGT for_crop 의 create_detection(process_pcd) 와 동일 — voxel downsample
    (DOWNSAMPLE_VOXEL_SIZE=0.01) 후 DBSCAN(eps=0.1, min_points=10), largest
    cluster 유지. DBSCAN 은 voxel 중심에만 돌리고 각 마스크 픽셀은 자기 voxel 의
    cluster 로 되돌려 cleaned 2D mask 를 만든다.

    denoise 실패(점 부족 / 전부 noise) 시 원본 mask 를 그대로 반환 (과도 제거 방지).
    """
    if mask is None or world_points is None:
        return mask
    H, W = world_points.shape[:2]
    if mask.shape != (H, W):
        import cv2 as _cv2
        mask = _cv2.resize(mask.astype(np.uint8), (W, H), interpolation=_cv2.INTER_NEAREST).astype(bool)
    ys, xs = np.where(mask)
    if ys.size < int(min_points):
        return mask
    pts = world_points[ys, xs]
    valid = np.linalg.norm(pts, axis=-1) > 0
    ys, xs, pts = ys[valid], xs[valid], pts[valid]
    if pts.shape[0] < int(min_points):
        return mask

    vs = float(voxel_size) if voxel_size and voxel_size > 0 else 0.05
    # 점 → voxel index → unique voxel (DBSCAN 은 voxel 중심에만)
    vidx = np.floor(pts / vs).astype(np.int64)
    uniq, inverse = np.unique(vidx, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    if uniq.shape[0] < int(dbscan_min_points):
        return mask  # voxel 너무 적음 → 그대로 둠
    centers = (uniq.astype(np.float64) + 0.5) * vs
    try:
        import open3d as o3d
        _pcd = o3d.geometry.PointCloud()
        _pcd.points = o3d.utility.Vector3dVector(centers)
        labels_v = np.asarray(_pcd.cluster_dbscan(
            eps=float(dbscan_eps), min_points=int(dbscan_min_points)))
    except Exception:
        return mask
    valid_lab = labels_v[labels_v >= 0]
    if valid_lab.size == 0:
        return mask  # 전부 noise → 원본 유지
    uvals, ucnts = np.unique(valid_lab, return_counts=True)
    largest = uvals[int(ucnts.argmax())]
    keep_voxel = labels_v == largest          # (M,) — 각 voxel 유지 여부
    keep_pt = keep_voxel[inverse]             # (N,) — 각 점은 자기 voxel 따라감
    if int(keep_pt.sum()) < int(min_points):
        return mask
    cleaned = np.zeros((H, W), dtype=bool)
    cleaned[ys[keep_pt], xs[keep_pt]] = True
    return cleaned


def _compute_mask_3d_bbox(
    mask: np.ndarray, world_points: np.ndarray, min_points: int = 16,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """detection mask 안 valid world points 의 AABB (min, max, all_pts).

    world_points: (H, W, 3) — gt_world_points[fid] (변환된 좌표계).
    mask 는 runner 에서 이미 denoise_mask 로 정제된 cleaned mask 라 가정 — 여기선
    별도 denoise 안 함 (denoise 1회 원칙).
    """
    if mask is None or world_points is None:
        return None
    H, W = world_points.shape[:2]
    if mask.shape != (H, W):
        import cv2 as _cv2
        mask = _cv2.resize(mask.astype(np.uint8), (W, H), interpolation=_cv2.INTER_NEAREST).astype(bool)
    pts = world_points[mask]
    valid = np.linalg.norm(pts, axis=-1) > 0
    pts = pts[valid]
    if pts.shape[0] < int(min_points):
        return None
    bmin = pts.min(axis=0).astype(np.float32)
    bmax = pts.max(axis=0).astype(np.float32)
    return bmin, bmax, pts


def _aabb_iou(a_min: np.ndarray, a_max: np.ndarray,
              b_min: np.ndarray, b_max: np.ndarray) -> float:
    """3D AABB IoU (volumetric). 두 box 가 안 겹치면 0."""
    inter_min = np.maximum(a_min, b_min)
    inter_max = np.minimum(a_max, b_max)
    inter_dims = np.maximum(0.0, inter_max - inter_min)
    inter_vol = float(np.prod(inter_dims))
    if inter_vol <= 0.0:
        return 0.0
    a_vol = float(np.prod(np.maximum(0.0, a_max - a_min)))
    b_vol = float(np.prod(np.maximum(0.0, b_max - b_min)))
    union = a_vol + b_vol - inter_vol
    return inter_vol / union if union > 1e-9 else 0.0


def _aabb_overlap_metrics(
    a_min: np.ndarray, a_max: np.ndarray,
    b_min: np.ndarray, b_max: np.ndarray,
) -> Tuple[float, float, float]:
    """Return (IoU, inter / det_vol, inter / obj_vol)."""
    inter_min = np.maximum(a_min, b_min)
    inter_max = np.minimum(a_max, b_max)
    inter_dims = np.maximum(0.0, inter_max - inter_min)
    inter_vol = float(np.prod(inter_dims))
    if inter_vol <= 0.0:
        return 0.0, 0.0, 0.0
    a_vol = float(np.prod(np.maximum(0.0, a_max - a_min)))
    b_vol = float(np.prod(np.maximum(0.0, b_max - b_min)))
    union = a_vol + b_vol - inter_vol
    iou = inter_vol / union if union > 1e-9 else 0.0
    det_cov = inter_vol / a_vol if a_vol > 1e-9 else 0.0
    obj_cov = inter_vol / b_vol if b_vol > 1e-9 else 0.0
    return float(iou), float(det_cov), float(obj_cov)


def _min_gauss_dist_to_det_points(tree, det_pts: np.ndarray, max_points: int = 2048) -> float:
    """Detection mask points 중 object Gaussian center에 가장 가까운 거리."""
    if tree is None or det_pts is None or det_pts.shape[0] == 0:
        return float("inf")
    pts = det_pts
    if pts.shape[0] > max_points:
        step = max(1, int(np.ceil(pts.shape[0] / float(max_points))))
        pts = pts[::step]
    d, _ = tree.query(pts.astype(np.float32), k=1)
    if np.size(d) == 0:
        return float("inf")
    return float(np.min(d))


def iggt_center_cd_per_frame(
    *,
    frame_idx: int,
    gobs: Dict[str, Any],                            # 'mask', 'iggt_feats', 'class_names', 'class_ids', 'confidence'
    depth_array: np.ndarray,
    intrinsics_4x4: np.ndarray,
    pose_4x4: np.ndarray,
    world_points: np.ndarray,                        # ★ gt_world_points[fid] — 3D bbox 계산용
    cache: BeforeCache,
    su_cfg: SUConfig,
) -> FrameCDResult:
    """단일 프레임 CD — gobs 안 detection 들에 대해 matched/created 판정.

    매칭 흐름 (사용자 결정):
      ① detection mask → 3D 투영 → AABB
      ② before 객체 bbox 와 IoU 비교 → 공간 cand
      ③ IGGT sim ≥ τ_iggt_sim 통과한 cand
      ④ K-Gauss μ 거리 ≤ τ_match 통과한 객체 → matched (alive)
    """

    masks       = _pick(gobs, "masks", "mask")
    confs       = _pick(gobs, "confidences", "confidence")
    class_ids   = _pick(gobs, "class_ids", "class_id")
    classes_arr = _pick(gobs, "class_names", "classes")
    iggt_feats  = gobs.get("iggt_feats", None)        # ★ per-detection chunk-local IGGT (8,)

    res = FrameCDResult(
        frame_idx=int(frame_idx),
        num_masks=0 if masks is None else len(masks),
        created_labels=[],
        created_det_indices=[],
        matched_object_internals=[],
        matched_object_indices=[],
        matched_records=[],
    )

    if masks is None or len(masks) == 0:
        return res
    if iggt_feats is None:
        # IGGT feat 없으면 매칭 불가 — 전체 frame skip
        return res

    Nobj = cache.obj_iggt_chunk_local.shape[0]
    if Nobj == 0:
        return res

    bg_set = {str(x).strip().lower() for x in (su_cfg.bg_class_names or ())}

    # before-side IGGT stack (chunk-local) — (N, D), L2-normed
    B = cache.obj_iggt_chunk_local
    valid_mask = cache.obj_iggt_valid
    bg_mask = cache.obj_is_background

    tau_match = max(float(su_cfg.tau_match_gaussian_dist), 1e-6)
    tau_clip  = float(su_cfg.tau_iggt_sim)
    denom_sim = max(1.0 - tau_clip, 1e-6)

    n_det = len(masks) if masks is not None else 0

    def _cls_name_from_det(i: int) -> str:
        # SGGT detector_llmdet: class_names 가 per-detection 리스트 (length=N)
        # concept-graphs style: classes 가 global 테이블 + class_id[i] index
        if classes_arr is not None:
            # per-detection 우선 (SGGT)
            if len(classes_arr) == n_det and i < len(classes_arr):
                return str(classes_arr[i])
            # global table fallback
            if class_ids is not None and i < len(class_ids):
                cid = int(class_ids[i])
                if 0 <= cid < len(classes_arr):
                    return str(classes_arr[cid])
            if i < len(classes_arr):
                return str(classes_arr[i])
        if class_ids is not None and i < len(class_ids):
            return str(int(class_ids[i]))
        return "unknown"

    tau_iou = float(su_cfg.tau_bbox_iou)
    tau_obj_cov = float(getattr(su_cfg, "tau_bbox_obj_coverage", 0.50))
    min_bbox_pts = int(su_cfg.min_det_bbox_points)
    # d_mask coverage 거리 경로 on/off
    use_cov_dist = bool(getattr(su_cfg, "use_coverage_dist_path", False))
    # containment 게이트 (K-Gaussian 기반)
    use_contain_gate = bool(getattr(su_cfg, "use_containment_gate", True))
    tau_gauss_cov    = float(getattr(su_cfg, "tau_gauss_coverage", 0.25))
    contain_radius   = float(getattr(su_cfg, "containment_radius", 0.12))
    min_det_pts_cont = int(getattr(su_cfg, "min_det_pts_for_containment", 32))

    for i in range(len(masks)):
        m = masks[i]
        if m is None:
            continue

        conf = float(confs[i]) if confs is not None else 0.0
        cls_hint = _cls_name_from_det(i)
        # bg detection 은 CD 에서 제외
        if su_cfg.skip_bg_in_cd and str(cls_hint).strip().lower() in bg_set:
            continue

        # ① detection mask → 3D AABB (변환된 좌표계).
        #    mask 는 runner 의 denoise_mask 로 이미 정제됨 → 여기선 denoise 안 함.
        mb = _compute_mask_3d_bbox(
            np.asarray(m, dtype=bool), world_points, min_points=min_bbox_pts,
        )
        if mb is None:
            continue
        det_bmin, det_bmax, det_pts = mb
        # detection 점군 KDTree — containment 게이트의 μ-coverage 계산용
        det_pts_tree = (
            cKDTree(det_pts.astype(np.float32))
            if (use_contain_gate and det_pts is not None and len(det_pts) >= min_det_pts_cont)
            else None
        )

        # mask center → world (K-Gauss μ 거리 검사용)
        center = mask_center_pixel(m)
        if center is None:
            continue
        cx, cy = center
        center_w = project_center_pixel_to_world(
            cx, cy, m, depth_array,
            intrinsics_4x4=intrinsics_4x4,
            pose_4x4=pose_4x4,
            depth_scale=su_cfg.depth_scale,
            center_depth_ksize=su_cfg.center_depth_ksize,
            min_depth=su_cfg.min_depth,
        )
        if center_w is None:
            # mask center projection 안 되면 mask 중심점 대신 detection 3D centroid 사용
            center_w = det_pts.mean(axis=0).astype(np.float32)

        # detection IGGT feat
        det_ft = iggt_feats[i] if i < len(iggt_feats) else None
        if det_ft is None:
            continue
        det_ft = np.asarray(det_ft, dtype=np.float32).reshape(-1)
        if det_ft.size != cache.feat_dim:
            continue
        n = float(np.linalg.norm(det_ft))
        if not np.isfinite(n) or n < su_cfg.eps:
            continue
        det_ft = det_ft / n

        # IGGT sim 사전 계산 (디버그/정렬용)
        sims = (B @ det_ft.reshape(-1, 1)).reshape(-1)
        sims = np.where(valid_mask, sims, -np.inf)
        if su_cfg.skip_bg_in_cd:
            sims = np.where(bg_mask, -np.inf, sims)

        # ② bbox 1차 cand (공간 필터)
        # IoU는 큰 noisy detection bbox 안에 작은 before object가 포함될 때 낮다.
        # 그래서 IoU OR object-coverage(intersection / before bbox volume)를 사용한다.
        cand_iou: List[Tuple[int, float, float]] = []  # (j, iou, obj_cov)
        contain_rejected: List[Dict[str, Any]] = []     # 진단용
        for j in range(Nobj):
            if cache.obj_bbox_min[j] is None or cache.obj_bbox_max[j] is None:
                continue
            if not valid_mask[j]:
                continue
            if su_cfg.skip_bg_in_cd and bg_mask[j]:
                continue
            iou, _det_cov, obj_cov = _aabb_overlap_metrics(
                det_bmin, det_bmax, cache.obj_bbox_min[j], cache.obj_bbox_max[j],
            )
            # 멀리 떨어진 객체만 컷오프(순수 compute 절감). 어느 정도라도 겹치면
            # 후보로 인정 — 진짜 판정은 IGGT sim·K-Gauss 거리가 함.
            # (이전: iou ≥ tau_iou OR obj_cov ≥ tau_obj_cov 임계값 게이트)
            if iou > 0.0 or obj_cov > 0.0:
                # Soft class text-similarity gate — detection class 와 before-object
                # class 가 텍스트적으로 같은 종류일 때만 후보 인정. box↔table 처럼
                # 명백히 다른 종류 차단, doorknob↔door handle 같은 synonym 허용,
                # cushion↔sofa 같은 부분-전체는 화이트리스트로 통과. flag 토글.
                if bool(getattr(su_cfg, "use_class_text_gate", False)):
                    from .class_text_sim import class_match_score
                    _ok, _ = class_match_score(
                        cls_hint, cache.obj_class[int(j)],
                        tau=float(getattr(su_cfg, "tau_class_text", 0.75)),
                    )
                    if not _ok:
                        continue
                # containment 게이트 — detection 점군이 후보 객체의 K-Gauss μ 중
                # 얼마나 덮는지 (gauss_coverage) 검사. 극히 일부만 덮으면 = 작은
                # detection 이 큰 객체 envelope 안에 들어간 것 → cand 제외.
                if use_contain_gate and det_pts_tree is not None:
                    tree_j = cache.obj_to_gauss_kdtree[j]
                    if tree_j is not None and getattr(tree_j, "n", 0) > 0:
                        mu_j = np.asarray(tree_j.data, dtype=np.float32)
                        d_mu, _ = det_pts_tree.query(mu_j, k=1)
                        covered = int(np.count_nonzero(np.asarray(d_mu) <= contain_radius))
                        gauss_cov = covered / float(mu_j.shape[0])
                        if gauss_cov < tau_gauss_cov:
                            contain_rejected.append({
                                "internal": int(j),
                                "obj_idx": int(cache.obj_index[int(j)]),
                                "class": cache.obj_class[int(j)],
                                "gauss_coverage": float(gauss_cov),
                                "covered": covered,
                                "n_gauss": int(mu_j.shape[0]),
                            })
                            continue
                cand_iou.append((int(j), iou, obj_cov))

        # ③ IGGT sim 게이트 (외관)
        cand_iggt: List[Tuple[int, float, float, float]] = []  # (j, iou, obj_cov, sim)
        for j, iou_j, obj_cov_j in cand_iou:
            sim_j = float(sims[j])
            if sim_j >= float(tau_clip):
                cand_iggt.append((j, iou_j, obj_cov_j, sim_j))

        # ④ K-Gauss μ 거리 검사 (정밀)
        best_j = -1
        best_d = float("inf")
        best_sim = -np.inf
        passed: List[Tuple[int, float, float, float, float]] = []   # (j, d, sim, iou, obj_cov)

        allow_match = (not su_cfg.use_det_conf_gate_for_match) or (conf >= float(su_cfg.tau_conf_match))

        for j, iou_j, obj_cov_j, sim_j in cand_iggt:
            tree = cache.obj_to_gauss_kdtree[j]
            if tree is None:
                continue
            d_center, _ = tree.query(center_w.astype(np.float32), k=1)
            d_center = float(d_center)
            # Coverage path (use_coverage_dist_path 로 on/off): mask center 가 큰
            # SAM mask 에서 엉뚱한 곳에 찍히는 경우 구제용. 부작용(흡수/오매칭)이
            # 커서 기본 OFF — 이때는 항상 d_center 만 사용.
            d_mask = (
                _min_gauss_dist_to_det_points(tree, det_pts)
                if (use_cov_dist and obj_cov_j >= tau_obj_cov) else float("inf")
            )
            d = min(d_center, d_mask)
            if d < best_d:
                best_d = d
                best_j = int(j)
                best_sim = sim_j

            if not allow_match:
                continue
            if d > tau_match:
                continue
            passed.append((int(j), d, sim_j, iou_j, obj_cov_j))

        # winner 선택: dist 게이트(≤ tau_match)는 이미 통과했으므로 모든 후보가
        # 공간적으로 타당하다. 그 중 "어느 객체인가" 는 IGGT sim 이 결정한다.
        # → IGGT sim 내림차순(동률 시 거리 오름차순) 정렬 후 top-M cap.
        # (거리 최소로만 고르면, 옮겨간 객체 자리를 차지한 가구의 detection 이
        #  그 가구가 아니라 더 가까운 옛 객체 K-Gauss 로 잘못 매칭된다.)
        passed.sort(key=lambda x: (-x[2], x[1]))
        max_m = int(su_cfg.max_alive_per_det)
        if max_m > 0 and len(passed) > max_m:
            passed = passed[:max_m]

        for jj, d, sim_j, iou_j, obj_cov_j in passed:
            res.matched_object_internals.append(int(jj))
            res.matched_object_indices.append(int(cache.obj_index[int(jj)]))
            res.matched_records.append({
                "internal_obj_idx": int(jj),
                "object_index": int(cache.obj_index[int(jj)]),
                "dist": float(d),
                "sim": float(sim_j),
                "bbox_iou": float(iou_j),
                "bbox_obj_coverage": float(obj_cov_j),
                "det_idx": int(i),
                "class_hint": cls_hint,
            })

        # 진단 — bbox IoU 통과한 cand 들의 sim/dist 도 dump
        cand_dump = []
        for j, iou_j, obj_cov_j in cand_iou[:8]:
            tree = cache.obj_to_gauss_kdtree[j]
            d_dbg = float(tree.query(center_w.astype(np.float32), k=1)[0]) if tree is not None else float("inf")
            g_cov = None
            if det_pts_tree is not None and tree is not None and getattr(tree, "n", 0) > 0:
                mu_dbg = np.asarray(tree.data, dtype=np.float32)
                d_mu_dbg, _ = det_pts_tree.query(mu_dbg, k=1)
                g_cov = float(np.count_nonzero(np.asarray(d_mu_dbg) <= contain_radius) / mu_dbg.shape[0])
            cand_dump.append({
                "internal": int(j),
                "obj_idx": int(cache.obj_index[int(j)]),
                "class": cache.obj_class[int(j)],
                "sim": float(sims[int(j)]),
                "dist": d_dbg,
                "dist_mask_points": _min_gauss_dist_to_det_points(tree, det_pts),
                "bbox_iou": float(iou_j),
                "bbox_obj_coverage": float(obj_cov_j),
                "gauss_coverage": g_cov,
            })
        res.debug_per_det.append({
            "det_idx": int(i),
            "class_hint": cls_hint,
            "conf": float(conf),
            "best_sim": float(best_sim) if best_sim != -np.inf else None,
            "best_d": float(best_d) if best_d != float("inf") else None,
            "best_j": int(best_j),
            "det_bbox_min": det_bmin.tolist(),
            "det_bbox_max": det_bmax.tolist(),
            "n_det_pts": int(len(det_pts)) if det_pts is not None else 0,
            "n_cand_iou": int(len(cand_iou)),
            "n_cand_iggt": int(len(cand_iggt)),
            "n_passed": int(len(passed)),
            "n_contain_rejected": int(len(contain_rejected)),
            "contain_rejected": contain_rejected[:8],
            "top_cands": cand_dump,
        })

        # created 판정
        if (not su_cfg.use_det_conf_gate_for_created) or (conf >= float(su_cfg.tau_conf_created)):
            if (best_j < 0) or (best_d > float(su_cfg.tau_new_gaussian_dist)):
                res.created_labels.append(str(cls_hint))
                res.created_det_indices.append(int(i))

    # dedup (순서 유지)
    def _dedup_list(seq):
        seen, out = set(), []
        for x in seq:
            if x not in seen:
                seen.add(x); out.append(x)
        return out

    res.created_labels = _dedup_list(res.created_labels)
    res.created_det_indices = _dedup_list(res.created_det_indices)
    res.matched_object_internals = _dedup_list(res.matched_object_internals)
    res.matched_object_indices = _dedup_list(res.matched_object_indices)
    return res
