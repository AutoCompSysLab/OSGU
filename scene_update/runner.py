"""Scene update 전체 orchestration.

Flow:
  1. Bootstrap: before_loader + new_input_loader + cache + IGGT + detector 초기화
  2. Anchor 선정 (default: all)
  3. Chunk 단위:
     a. forward #1: 새 chunk N raw frames → keyframe 선정
     b. forward #2: anchor + selected new keyframes → per-pixel IGGT
     c. before-side IGGT feat (anchor mask pool) → cache 갱신
     d. per new-keyframe: detect → IGGT pool → CD → alive 누적 + created chunk-local 누적
  4. Cross-chunk merge (모든 chunk 끝나고 한 번에, spatial only)
  5. Final post (consec confirm + filter + spatial merge)
  6. appeared K-Gauss 부여
  7. scene_writer: 산출물 + GLB
"""

from __future__ import annotations

import logging
import json
import os
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from . import (
    anchor_selector,
    before_cache as bc_mod,
    change_detection as cd_mod,
    created_chunk_merge,
    cross_chunk_merge,
    detection as det_mod,
    final_post,
    iggt_chunk_runner,
    iggt_keyframe_selector,
    iggt_pool,
    repr_for_appeared,
    scene_writer,
)
from .before_loader import BeforeScene, load_before_scene, load_frame_masks
from .config import SUConfig, resolve_save_dir, resolve_scene_name
from .new_input_loader import load_next_sequence

logger = logging.getLogger(__name__)


def _max_consecutive(vals: List[int], max_gap: int = 1) -> int:
    vals = sorted({int(x) for x in vals})
    if not vals:
        return 0
    gap = max(1, int(max_gap))
    best = 1
    run = 1
    for prev, cur in zip(vals, vals[1:]):
        if cur - prev <= gap:
            run += 1
        else:
            best = max(best, run)
            run = 1
    return max(best, run)


def _write_appeared_candidate_debug(
    path: str,
    objs: List[Dict[str, Any]],
    *,
    min_consecutive_frames: int,
    min_total_detections: int,
    max_gap: int,
) -> None:
    rows = []
    for i, o in enumerate(objs):
        frames = [int(x) for x in (o.get("_cd_frames", []) or [])]
        obs = [int(x) for x in (o.get("_cd_obs_indices", []) or [])]
        max_run_obs = _max_consecutive(obs, max_gap=max_gap)
        max_run_frame = _max_consecutive(frames)
        total = int(o.get("num_detections", 0) or 0)
        rows.append({
            "candidate_id": int(i),
            "class_name": str(o.get("class_name", "unknown")),
            "num_detections": total,
            "n_points": int(o.get("n_points", 0) or 0),
            "frames": frames,
            "keyframe_orders": obs,
            "max_run_keyframe_order": int(max_run_obs),
            "max_run_raw_frame": int(max_run_frame),
            "passes_consec": bool(max_run_obs >= min_consecutive_frames),
            "passes_total": bool(total >= min_total_detections),
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "num_candidates": len(rows),
            "min_consecutive_frames": int(min_consecutive_frames),
            "min_total_detections": int(min_total_detections),
            "consecutive_obs_gap": int(max_gap),
            "objects": rows,
        }, f, indent=2, ensure_ascii=False)


def _ensure_intrinsics_4x4(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    if K.shape == (4, 4):
        return K
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = K[:3, :3]
    return out


def _ensure_pose_4x4(ext_3x4: np.ndarray) -> np.ndarray:
    P = np.asarray(ext_3x4, dtype=np.float64)
    if P.shape == (4, 4):
        return P
    out = np.eye(4, dtype=np.float64)
    out[:3, :4] = P
    return out


def _load_rgb(path: str, image_size_wh) -> np.ndarray:
    """원본 RGB 로드 후 cfg.IMAGE_SIZE 로 리사이즈."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read RGB: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    w, h = image_size_wh
    if img.shape[0] != h or img.shape[1] != w:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return img


def _classes_for_detector() -> List[str]:
    """static tagging 일 때 prompt 로 들어갈 class 리스트."""
    from mapping import pipeline_config as _base_cfg
    classes_file = getattr(_base_cfg, "CLASSES_FILE", None)
    if classes_file and os.path.isfile(classes_file):
        with open(classes_file, "r", encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip()]
    return list(getattr(_base_cfg, "CLASSES", []) or [])


# ─────────────────────────────────────────────────────────────────────────────
# Main entry
# ─────────────────────────────────────────────────────────────────────────────
def run_scene_update(su_cfg: SUConfig) -> Dict[str, Any]:
    t_run_start = time.time()
    timings: Dict[str, float] = {}

    # ─── Bootstrap: before scene + new sequence ───────────────────────────
    t = time.time()
    before: BeforeScene = load_before_scene(su_cfg.before_scene_dir)
    su_cfg.scene_name = su_cfg.scene_name or before.scene_name or resolve_scene_name(su_cfg.before_scene_dir)
    save_dir = resolve_save_dir(su_cfg)
    os.makedirs(save_dir, exist_ok=True)
    timings["01_load_before"] = time.time() - t

    # ─── New sequence ─────────────────────────────────────────────────────
    t = time.time()
    next_data = load_next_sequence(
        su_cfg.new_target_dir,
        image_size=tuple(su_cfg.image_size),
        cam_params_path=su_cfg.cam_params_path or None,
        stride=int(su_cfg.stride),
        apply_initial_coord_align=su_cfg.apply_initial_coord_align,
        initial_scene_meta=before.scene_meta,
    )
    logger.info(f"[runner] stride={int(su_cfg.stride)} (from base cfg DATASETS)")
    timings["02_load_next"] = time.time() - t

    image_paths: List[str]   = next_data["image_paths"]
    depth_paths: List[str]   = next_data["depth_paths"]
    gt_depth:    np.ndarray  = next_data["gt_depth"]              # (N, H, W)
    gt_extrinsic: np.ndarray = next_data["gt_extrinsic"]          # (N, 3, 4)
    gt_world:    np.ndarray  = next_data["gt_world_points"]       # (N, H, W, 3)
    intrinsic:   np.ndarray  = next_data["intrinsic"]             # (3, 3)
    K4 = _ensure_intrinsics_4x4(intrinsic)
    image_size_wh = tuple(su_cfg.image_size)

    # ─── Debug overlay GLB: K-Gauss + new pcd (좌표 정합 확인용) ────────
    # 새 시퀀스 데이터가 K-Gauss 와 같은 frame 에 있는지 시각적으로 즉시 확인.
    if getattr(su_cfg, "viz_debug_overlay", True):
        try:
            from .viz_change import export_kgauss_vs_new_overlay_glb
            export_kgauss_vs_new_overlay_glb(
                before_objects=before.objects,
                new_world_points=next_data["gt_world_points"],
                new_image_paths=image_paths,
                save_path=os.path.join(save_dir, f"{su_cfg.scene_name}_debug_kgauss_vs_new.glb"),
                max_frames=None,         # ★ 전체 frame (99 strided)
                pixel_stride=5,          # 605k points (dense 충분)
                sphere_radius=0.08,      # 8cm — 방 크기 대비 잘 보임
            )
        except Exception as _e:
            logger.warning(f"[runner] debug overlay GLB failed: {_e}", exc_info=True)

    # ─── Anchor selection ─────────────────────────────────────────────────
    t = time.time()
    anchors = anchor_selector.select_anchors(
        before.anchor_frames, before.objects,
        strategy="all",   # 결정사항 #3: RGB_D_for_next 전체
    )
    anchor_rgb_paths = [a.rgb_path for a in anchors if a.rgb_path]
    n_anchor = len(anchor_rgb_paths)
    logger.info(f"[runner] anchor frames: {n_anchor}")
    timings["03_anchor_select"] = time.time() - t

    # ─── anchor mask 없는 before 객체 제외 ────────────────────────────────
    # before-side IGGT feature 는 오직 anchor frame 의 mask 로만 얻는다. anchor
    # frame 어디에도 mask 가 없는 객체는 관측 자체가 불가 → IGGT feature 를
    # 못 만들고, 매칭이 영영 불가능해 무조건 'disappeared' 로 떨어진다 (false
    # disappeared). 판단 근거가 없으므로 disappear/alive 평가 대상에서 제외한다.
    _anchor_mask_objs: set = set()
    for _rec in anchors:
        try:
            _m = load_frame_masks(_rec)
            if _m:
                _anchor_mask_objs.update(int(k) for k in _m.keys())
        except Exception:
            pass
    _dropped = [o for o in before.objects if int(o.index) not in _anchor_mask_objs]
    if _dropped:
        before.objects = [o for o in before.objects if int(o.index) in _anchor_mask_objs]
        before.obj_index_to_internal = {int(o.index): i for i, o in enumerate(before.objects)}
        logger.info(
            f"[runner] anchor mask 없는 before 객체 {len(_dropped)}개 disappear/alive "
            f"평가 제외: " + ", ".join(f"obj{o.index}({o.class_name})" for o in _dropped)
        )

    # ─── Cache ────────────────────────────────────────────────────────────
    cache = bc_mod.build_before_cache(before.objects, feat_dim=int(su_cfg.feat_dim))
    obj_index_to_internal = before.obj_index_to_internal  # canonical → internal

    # ─── IGGT + detector init ─────────────────────────────────────────────
    t = time.time()
    import torch
    from mapping import pipeline_config as _base_cfg
    iggt_model = iggt_chunk_runner.load_iggt(_base_cfg.MODEL_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    timings["04_iggt_load"] = time.time() - t

    t = time.time()
    det_handles = det_mod.init_detector(device=device)
    classes_for_det = _classes_for_detector()
    timings["05_detector_init"] = time.time() - t

    gpu_memory: Dict[str, Optional[float]] = {
        "after_model_load_allocated_gb": None,
        "after_model_load_reserved_gb": None,
        "core_peak_allocated_gb": None,
        "core_peak_reserved_gb": None,
    }
    if torch.cuda.is_available():
        gpu_memory["after_model_load_allocated_gb"] = torch.cuda.memory_allocated() / (1024 ** 3)
        gpu_memory["after_model_load_reserved_gb"] = torch.cuda.memory_reserved() / (1024 ** 3)
        torch.cuda.reset_peak_memory_stats()
    t_update_core_start = time.time()

    # ─── Pre-load anchor RGB list (paths only; IGGT load_and_preprocess_images
    #       가 forward 안에서 디스크에서 다시 읽음. 메모리 절약) ────────────────
    # (anchor 마스크는 chunk forward 후 npz 로딩)

    # ─── alive_flags / created pool / debug ───────────────────────────────
    N_before = len(before.objects)
    alive_flags = np.zeros(N_before, dtype=bool)
    chunk_locals_pool: List[List[Dict[str, Any]]] = []
    frame_change_debug: List[Dict[str, Any]] = []
    per_chunk_debug: List[Dict[str, Any]] = []
    processed_keyframe_order = 0
    total_keyframes = 0
    total_detection_calls = 0
    total_masks_raw = 0
    total_masks_after_denoise = 0
    total_iggt_input_images = 0
    chunk_phase_timings: Dict[str, float] = {
        "chunk_iggt_forward_keyframe_select": 0.0,
        "chunk_iggt_forward_anchor_plus_kf": 0.0,
        "chunk_before_iggt_pool": 0.0,
        "chunk_detection": 0.0,
        "chunk_mask_denoise": 0.0,
        "chunk_iggt_pool_new": 0.0,
        "chunk_change_detection": 0.0,
        "chunk_created_merge": 0.0,
    }

    # ─── Chunk loop ───────────────────────────────────────────────────────
    t = time.time()
    N_new = len(image_paths)
    chunk_size = int(su_cfg.iggt_chunk_size)
    chunks = [(s, min(s + chunk_size, N_new)) for s in range(0, N_new, chunk_size)]
    logger.info(f"[runner] N_new={N_new}, chunks={len(chunks)}")

    for ci, (cs, ce) in enumerate(chunks):
        t_chunk = time.time()
        new_indices = list(range(cs, ce))
        new_rgb_paths = [image_paths[i] for i in new_indices]
        logger.info(f"[runner] chunk {ci+1}/{len(chunks)} new frames [{cs}..{ce-1}]")

        # ─── forward #1: new chunk 만 → keyframe 선정 ─────────────────────
        _tp = time.time()
        pf_new = iggt_chunk_runner.forward_iggt(
            iggt_model, new_rgb_paths,
            image_size=image_size_wh, device=device,
        )                              # (K_new, H, W, D)
        total_iggt_input_images += len(new_rgb_paths)
        # select_keyframes 는 "global indices" 를 chunk_frame_indices 의 부분집합으로 반환
        kf_global = iggt_keyframe_selector.select_keyframes_iggt_fps_variance(
            pf_new, list(range(len(new_indices))),
        )                              # local indices into new_indices
        kf_local = sorted(set(kf_global))
        kf_global_idx = [new_indices[k] for k in kf_local]
        total_keyframes += len(kf_local)
        logger.info(f"[runner] chunk {ci+1}: K_new keyframes = {len(kf_local)} of {len(new_indices)}")
        del pf_new
        chunk_phase_timings["chunk_iggt_forward_keyframe_select"] += time.time() - _tp

        if not kf_local:
            chunk_locals_pool.append([])
            continue

        # ─── forward #2: anchor + selected new keyframes ───────────────────
        kf_rgb_paths = [image_paths[i] for i in kf_global_idx]
        combined_paths = list(anchor_rgb_paths) + kf_rgb_paths
        _tp = time.time()
        pf_combined = iggt_chunk_runner.forward_iggt(
            iggt_model, combined_paths,
            image_size=image_size_wh, device=device,
        )                              # (M + K_new, H, W, D)
        total_iggt_input_images += len(combined_paths)
        chunk_phase_timings["chunk_iggt_forward_anchor_plus_kf"] += time.time() - _tp

        # anchor 부분, new 부분 분리
        n_anc = len(anchor_rgb_paths)
        pf_anchor = pf_combined[:n_anc]      # (M, H, W, D)
        pf_new_kf = pf_combined[n_anc:]      # (K_new, H, W, D)

        # ─── chunk-local before-IGGT feat (anchor mask pool, area-weighted) ─
        # 각 anchor 에서 sum_vec(D) + n_pixels 를 누적 → 마지막에 sum/n_total → L2-norm.
        # 큰 mask (객체 잘 보임) 의 feat 에 더 weight.
        _tp = time.time()
        bc_mod.reset_chunk_iggt(cache)
        for ai, rec in enumerate(anchors):
            if ai >= pf_anchor.shape[0]:
                break
            masks_per_obj = load_frame_masks(rec)
            if not masks_per_obj:
                continue
            feat_map = pf_anchor[ai]    # (H, W, D)
            for canonical_idx, mask in masks_per_obj.items():
                internal_i = obj_index_to_internal.get(int(canonical_idx))
                if internal_i is None:
                    continue
                if cache.obj_is_background[internal_i]:
                    continue
                sc = iggt_pool.pool_sum_count(feat_map, mask)
                if sc is None:
                    continue
                sum_vec, n_pix = sc
                bc_mod.accumulate_obj_iggt_area_weighted(cache, internal_i, sum_vec, n_pix)
        bc_mod.normalize_obj_iggt(cache)
        chunk_phase_timings["chunk_before_iggt_pool"] += time.time() - _tp
        logger.info(
            f"[runner] chunk {ci+1}: before-IGGT chunk-local set for "
            f"{int(cache.obj_iggt_valid.sum())}/{N_before} objects"
        )

        # ─── per new-keyframe: detect + IGGT pool + CD ───────────────────
        chunk_local_created: List[Dict[str, Any]] = []
        chunk_stat_frames: List[Dict[str, Any]] = []

        for kf_pos, fid in enumerate(kf_global_idx):
            obs_idx = processed_keyframe_order
            processed_keyframe_order += 1
            rgb = _load_rgb(image_paths[fid], image_size_wh)
            depth = gt_depth[fid]
            world = gt_world[fid]
            pose4 = _ensure_pose_4x4(gt_extrinsic[fid])

            # detection
            try:
                _tp = time.time()
                gobs = det_mod.detect_frame(
                    image_paths[fid], det_handles,
                    image_size=image_size_wh,
                    classes=classes_for_det,
                    yolo_conf=float(getattr(_base_cfg, "YOLO_CONF", 0.10)),
                    mask_area_threshold=int(su_cfg.mask_area_threshold),
                    max_bbox_area_ratio=float(su_cfg.max_bbox_area_ratio),
                    skip_bg_classes=list(getattr(_base_cfg, "SKIP_BG_CLASSES", ()) or ()),
                    mask_conf_threshold=float(su_cfg.mask_conf_threshold),
                )
                total_detection_calls += 1
                chunk_phase_timings["chunk_detection"] += time.time() - _tp
            except Exception as e:
                logger.warning(f"detect failed at fid={fid}: {e}")
                continue

            masks = gobs.get("masks", None)
            if masks is None:
                masks = gobs.get("mask", None)
            if masks is None or (hasattr(masks, "__len__") and len(masks) == 0):
                continue
            total_masks_raw += len(masks)

            # ── raw 마스크 1회 denoise (DBSCAN) → cleaned mask ───────────────
            # 이후 IGGT pool / change_detection / chunk-local 결합이 모두 같은
            # cleaned mask 를 사용 → denoise 1번으로 통일.
            if su_cfg.dbscan_remove_noise:
                _tp = time.time()
                _raw_px = sum(int(np.asarray(m).sum()) for m in masks if m is not None)
                masks = [
                    (cd_mod.denoise_mask(
                        np.asarray(m, dtype=bool), world,
                        dbscan_eps=float(su_cfg.dbscan_eps),
                        dbscan_min_points=int(su_cfg.dbscan_min_points),
                        min_points=int(su_cfg.min_det_bbox_points),
                        voxel_size=float(su_cfg.downsample_voxel),  # for_crop 과 동일 (0.01)
                    ) if m is not None else None)
                    for m in masks
                ]
                _cln_px = sum(int(np.asarray(m).sum()) for m in masks if m is not None)
                logger.info(
                    f"[runner] fid={fid} mask denoise: {len(masks)} masks, "
                    f"{_raw_px} → {_cln_px} px ({_raw_px - _cln_px} 제거)"
                )
                chunk_phase_timings["chunk_mask_denoise"] += time.time() - _tp
            total_masks_after_denoise += len(masks)
            gobs["masks"] = masks
            gobs.pop("mask", None)

            # detection mask 마다 IGGT pool (new keyframe feature map 에서)
            _tp = time.time()
            feat_map_new = pf_new_kf[kf_pos]
            iggt_per_det = []
            for m in masks:
                if m is None:
                    iggt_per_det.append(None)
                else:
                    iggt_per_det.append(iggt_pool.pool_l2(feat_map_new, np.asarray(m, dtype=bool)))
            gobs["iggt_feats"] = iggt_per_det
            chunk_phase_timings["chunk_iggt_pool_new"] += time.time() - _tp

            # change detection
            _tp = time.time()
            res = cd_mod.iggt_center_cd_per_frame(
                frame_idx=int(fid),
                gobs=gobs,
                depth_array=depth,
                intrinsics_4x4=K4,
                pose_4x4=pose4,
                world_points=world,                # ★ 변환된 world points (bbox 계산용)
                cache=cache,
                su_cfg=su_cfg,
            )
            chunk_phase_timings["chunk_change_detection"] += time.time() - _tp

            if res.matched_object_internals:
                idxs = np.asarray(res.matched_object_internals, dtype=np.int64)
                alive_flags[idxs] = True

            # created accumulation (chunk-local)
            if res.created_det_indices:
                _tp = time.time()
                created_chunk_merge.add_detections_to_chunk_locals(
                    chunk_local_created=chunk_local_created,
                    created_det_indices=res.created_det_indices,
                    gobs=gobs,
                    world_points=world,
                    depth=depth,
                    image_rgb=rgb,
                    frame_idx=int(fid),
                    chunk_idx=int(ci),
                    obs_idx=int(obs_idx),
                    su_cfg=su_cfg,
                    voxel_size=float(su_cfg.downsample_voxel),
                )
                chunk_phase_timings["chunk_created_merge"] += time.time() - _tp

            if su_cfg.save_per_frame_debug:
                chunk_stat_frames.append({
                    "frame_idx": int(fid),
                    "keyframe_order": int(obs_idx),
                    "num_masks": int(res.num_masks),
                    "matched_object_indices": res.matched_object_indices,
                    "created_labels": res.created_labels,
                    "created_det_indices": res.created_det_indices,
                    "matched_records": res.matched_records,
                    "debug_per_det": res.debug_per_det,
                })

        # 청크 내 최소 누적 횟수 필터 (cross_chunk 진입 전)
        _mn = int(getattr(su_cfg, "min_chunk_local_detections", 1))
        if _mn > 1:
            _before = len(chunk_local_created)
            chunk_local_created = [
                o for o in chunk_local_created
                if int(o.get("num_detections", 0)) >= _mn
            ]
            logger.info(
                f"[runner] chunk {ci}: min_chunk_local_detections={_mn} → "
                f"{_before} → {len(chunk_local_created)}"
            )
        chunk_locals_pool.append(chunk_local_created)
        per_chunk_debug.append({
            "chunk_idx": int(ci),
            "frame_range": [int(cs), int(ce - 1)],
            "n_keyframes": len(kf_local),
            "chunk_local_count": len(chunk_local_created),
            "n_alive_so_far": int(alive_flags.sum()),
            "frames": chunk_stat_frames if su_cfg.save_per_frame_debug else None,
            "elapsed_sec": time.time() - t_chunk,
        })
        if su_cfg.save_per_frame_debug:
            frame_change_debug.extend(chunk_stat_frames)

        del pf_combined, pf_anchor, pf_new_kf
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    timings["06_chunk_loop"] = time.time() - t

    # ─── Cross-chunk merge ────────────────────────────────────────────────
    t = time.time()
    global_appeared = cross_chunk_merge.promote_chunk_locals_to_global(
        chunk_locals_pool, su_cfg=su_cfg,
    )
    _write_appeared_candidate_debug(
        os.path.join(save_dir, "appeared_candidates_before_final.json"),
        global_appeared,
        min_consecutive_frames=int(su_cfg.min_consecutive_frames),
        min_total_detections=int(su_cfg.min_total_detections),
        max_gap=int(getattr(su_cfg, "consecutive_obs_gap", 1)),
    )
    timings["07_cross_chunk"] = time.time() - t

    # ─── Final post (consec + filter + spatial-final) ─────────────────────
    t = time.time()
    final_appeared = final_post.run_final_post(global_appeared, su_cfg)
    timings["08_final_post"] = time.time() - t

    # ─── K-Gauss for appeared ────────────────────────────────────────────
    t = time.time()
    repr_for_appeared.attach_k_gaussian_to_appeared(final_appeared, su_cfg)
    timings["09_kgauss_appeared"] = time.time() - t

    # ─── Disappeared ─────────────────────────────────────────────────────
    disappeared_internals = [
        i for i in range(N_before)
        if (not bool(alive_flags[i])) and (not cache.obj_is_background[i])
    ]

    # ─── Write ────────────────────────────────────────────────────────────
    t = time.time()
    paths = scene_writer.write_all(
        save_dir=save_dir,
        scene_name=su_cfg.scene_name,
        su_cfg=su_cfg,
        before_objects=before.objects,
        alive_flags=alive_flags,
        disappeared_internals=disappeared_internals,
        appeared_objects=final_appeared,
        frame_change_debug=frame_change_debug if su_cfg.save_per_frame_debug else None,
        per_chunk_debug=per_chunk_debug if su_cfg.save_per_chunk_debug else None,
        gt_extrinsic=gt_extrinsic,
    )
    timings["10_write"] = time.time() - t
    timings["TOTAL_WALL"] = time.time() - t_run_start
    timings["TOTAL_EXCL_LOADS"] = time.time() - t_update_core_start
    if torch.cuda.is_available():
        gpu_memory["core_peak_allocated_gb"] = torch.cuda.max_memory_allocated() / (1024 ** 3)
        gpu_memory["core_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / (1024 ** 3)
    detection_sec = float(chunk_phase_timings.get("chunk_detection", 0.0))
    iggt_sec = float(
        chunk_phase_timings.get("chunk_iggt_forward_keyframe_select", 0.0)
        + chunk_phase_timings.get("chunk_iggt_forward_anchor_plus_kf", 0.0)
    )
    efficiency: Dict[str, Any] = {
        "num_frames": int(N_new),
        "num_chunks": int(len(chunks)),
        "num_keyframes": int(total_keyframes),
        "keyframe_ratio": float(total_keyframes / N_new) if N_new else 0.0,
        "stride": int(su_cfg.stride),
        "num_detection_calls": int(total_detection_calls),
        "num_masks_raw": int(total_masks_raw),
        "num_masks_after_denoise": int(total_masks_after_denoise),
        "avg_masks_per_detection_call": float(total_masks_after_denoise / total_detection_calls) if total_detection_calls else 0.0,
        "total_iggt_input_images": int(total_iggt_input_images),
        "frames_per_sec_excl_loads": float(N_new / timings["TOTAL_EXCL_LOADS"]) if timings["TOTAL_EXCL_LOADS"] > 0 else 0.0,
        "keyframes_per_sec_excl_loads": float(total_keyframes / timings["TOTAL_EXCL_LOADS"]) if timings["TOTAL_EXCL_LOADS"] > 0 else 0.0,
        "detection_sec_per_keyframe": float(detection_sec / total_detection_calls) if total_detection_calls else 0.0,
        "iggt_sec_per_input_image": float(iggt_sec / total_iggt_input_images) if total_iggt_input_images else 0.0,
        "alive_ratio": float(alive_flags.sum() / N_before) if N_before else 0.0,
        "num_before": int(N_before),
        "num_alive": int(alive_flags.sum()),
        "num_disappeared": int(len(disappeared_internals)),
        "num_appeared": int(len(final_appeared)),
    }

    # ─── Timings ──────────────────────────────────────────────────────────
    total = sum(v for k, v in timings.items() if not k.startswith("TOTAL_"))
    logger.info("=" * 60)
    for k, v in timings.items():
        pct = (v / total * 100.0) if total > 0 and not k.startswith("TOTAL_") else 0.0
        logger.info(f"  {k:<35s}: {v:7.2f}s  ({pct:.1f}%)")
    logger.info("  " + "-" * 55)
    for k, v in chunk_phase_timings.items():
        logger.info(f"  {k:<35s}: {v:7.2f}s")
    logger.info("  " + "-" * 55)
    for k, v in efficiency.items():
        if isinstance(v, float):
            logger.info(f"  {k:<35s}: {v:7.4f}")
        else:
            logger.info(f"  {k:<35s}: {v}")
    for k, v in gpu_memory.items():
        if v is None:
            logger.info(f"  {k:<35s}: n/a")
        else:
            logger.info(f"  {k:<35s}: {v:7.3f} GB")
    logger.info(f"  {'TOTAL':<25s}: {total:7.2f}s")
    logger.info("=" * 60)
    logger.info(
        f"[runner] alive={int(alive_flags.sum())}/{N_before} | "
        f"disappeared={len(disappeared_internals)} | "
        f"appeared={len(final_appeared)} | save_dir={save_dir}"
    )
    timing_payload = {
        "timings": timings,
        "chunk_phase_timings": chunk_phase_timings,
        "efficiency": efficiency,
        "gpu_memory": gpu_memory,
        "notes": {
            "TOTAL_EXCL_LOADS": "Measured after IGGT model load and detector init; includes update processing, IGGT forward, per-frame detection inference, merge, final post, and write.",
            "TOTAL_WALL": "Measured from run_scene_update entry through final write.",
            "core_peak_allocated_gb": "Peak CUDA memory after resetting peak stats immediately after IGGT and detector initialization.",
        },
    }
    timing_json_path = os.path.join(save_dir, "timings.json")
    try:
        with open(timing_json_path, "w", encoding="utf-8") as f:
            json.dump(timing_payload, f, indent=2, ensure_ascii=False)
        logger.info(f"[runner] timings json: {timing_json_path}")
    except Exception as e:
        logger.warning(f"[runner] failed to write timings json: {e}")

    return {
        "save_dir": save_dir,
        "scene_name": su_cfg.scene_name,
        "num_before": N_before,
        "num_alive": int(alive_flags.sum()),
        "num_disappeared": len(disappeared_internals),
        "num_appeared": len(final_appeared),
        "timings": timings,
        "chunk_phase_timings": chunk_phase_timings,
        "efficiency": efficiency,
        "gpu_memory": gpu_memory,
        "paths": paths,
    }
