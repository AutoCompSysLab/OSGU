"""산출물 저장:

  - disappeared_object_indices.txt
  - disappeared_with_class.txt
  - disappeared_summary.json
  - appeared_3d_objects/created_obj_XXX.ply
  - appeared_3d_objects/summary.json
  - alive_flags.json
  - frame_change_debug.json
  - per_chunk_debug/chunk_NN.json (옵션)
  - {scene}_disappeared.glb / _appeared.glb / _change_combined.glb (viz_change 호출)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import open3d as o3d

from .before_loader import BeforeObject
from .config import SUConfig
from .viz_change import (
    export_appeared_glb,
    export_change_combined_glb,
    export_disappeared_glb,
)

logger = logging.getLogger(__name__)


def _safe_json(obj: Any) -> Any:
    """numpy / open3d 객체 직렬화."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def write_all(
    *,
    save_dir: str,
    scene_name: str,
    su_cfg: SUConfig,
    before_objects: List[BeforeObject],
    alive_flags: np.ndarray,
    disappeared_internals: List[int],
    appeared_objects: List[Dict[str, Any]],
    frame_change_debug: Optional[List[Dict[str, Any]]] = None,
    per_chunk_debug: Optional[List[Dict[str, Any]]] = None,
    gt_extrinsic: Optional[np.ndarray] = None,
) -> Dict[str, str]:
    os.makedirs(save_dir, exist_ok=True)
    paths: Dict[str, str] = {}

    # ─── disappeared lists ────────────────────────────────────────────────
    disappeared_objs = [before_objects[i] for i in disappeared_internals]

    p_idx = os.path.join(save_dir, "disappeared_object_indices.txt")
    with open(p_idx, "w", encoding="utf-8") as f:
        for o in disappeared_objs:
            f.write(f"{int(o.index)}\n")
    paths["disappeared_indices_txt"] = p_idx

    p_cls = os.path.join(save_dir, "disappeared_with_class.txt")
    with open(p_cls, "w", encoding="utf-8") as f:
        for o in disappeared_objs:
            f.write(f"{int(o.index)}\t{o.class_name}\n")
    paths["disappeared_with_class_txt"] = p_cls

    p_sum = os.path.join(save_dir, "disappeared_summary.json")
    with open(p_sum, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_disappeared": len(disappeared_objs),
                "objects": [
                    {
                        "index": int(o.index),
                        "class_name": o.class_name,
                        "clip_label": o.clip_label,
                        "centroid": _safe_json(o.centroid),
                        "bbox_min": _safe_json(o.bbox_min),
                        "bbox_max": _safe_json(o.bbox_max),
                        "n_points": int(o.n_points),
                        "num_detections": int(o.num_detections),
                    }
                    for o in disappeared_objs
                ],
            },
            f, indent=2, ensure_ascii=False, default=_safe_json,
        )
    paths["disappeared_summary_json"] = p_sum

    # ─── alive flags ──────────────────────────────────────────────────────
    p_alive = os.path.join(save_dir, "alive_flags.json")
    with open(p_alive, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_before": int(alive_flags.size),
                "num_alive": int(alive_flags.sum()),
                "alive_flags": [bool(x) for x in alive_flags.tolist()],
                "alive_indices": [int(before_objects[i].index)
                                  for i in range(len(before_objects)) if bool(alive_flags[i])],
            },
            f, indent=2, ensure_ascii=False,
        )
    paths["alive_flags_json"] = p_alive

    # ─── appeared objects ─────────────────────────────────────────────────
    appeared_dir = os.path.join(save_dir, "appeared_3d_objects")
    os.makedirs(appeared_dir, exist_ok=True)

    summary = []
    for ai, obj in enumerate(appeared_objects):
        pcd = obj.get("pcd")
        ply_name = f"appeared_obj_{ai:03d}.ply"
        ply_path = os.path.join(appeared_dir, ply_name)
        n_pts = 0
        center = None
        if pcd is not None and len(pcd.points) > 0:
            try:
                o3d.io.write_point_cloud(ply_path, pcd)
            except Exception as e:
                logger.warning(f"failed to write {ply_path}: {e}")
            pts = np.asarray(pcd.points)
            n_pts = int(pts.shape[0])
            center = pts.mean(axis=0).astype(np.float32).tolist() if pts.size > 0 else None

        summary.append({
            "appeared_obj_id": int(ai),
            "class_name": str(obj.get("class_name", "unknown")),
            "num_detections": int(obj.get("num_detections", 0)),
            "n_points": n_pts,
            "centroid": center,
            "ply": ply_name,
            "src_chunk": int(obj.get("src_chunk", -1)),
            "consec_max_run": int(obj.get("_cd_max_run", 0)),
            "consec_max_run_confirm": int(obj.get("_cd_max_run_confirm", obj.get("_cd_max_run", 0))),
            "consec_max_gap": int(obj.get("_cd_consecutive_max_gap", 1)),
            "frames": list(obj.get("_cd_frames", []) or []),
            "keyframe_orders": list(obj.get("_cd_obs_indices", []) or []),
        })
    with open(os.path.join(appeared_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"num_appeared": len(summary), "objects": summary}, f, indent=2, ensure_ascii=False)
    paths["appeared_dir"] = appeared_dir

    # ─── per-frame debug ──────────────────────────────────────────────────
    if frame_change_debug is not None and su_cfg.save_per_frame_debug:
        p_fr = os.path.join(save_dir, "frame_change_debug.json")
        with open(p_fr, "w", encoding="utf-8") as f:
            json.dump(frame_change_debug, f, indent=2, ensure_ascii=False, default=_safe_json)
        paths["frame_change_debug_json"] = p_fr

    if per_chunk_debug is not None and su_cfg.save_per_chunk_debug:
        chunk_dir = os.path.join(save_dir, "per_chunk_debug")
        os.makedirs(chunk_dir, exist_ok=True)
        for entry in per_chunk_debug:
            ci = int(entry.get("chunk_idx", -1))
            with open(os.path.join(chunk_dir, f"chunk_{ci:03d}.json"), "w", encoding="utf-8") as f:
                json.dump(entry, f, indent=2, ensure_ascii=False, default=_safe_json)
        paths["per_chunk_debug_dir"] = chunk_dir

    # ─── GLB 시각화 ────────────────────────────────────────────────────────
    if su_cfg.viz_glb_enabled:
        alive_objs = [before_objects[i] for i in range(len(before_objects)) if bool(alive_flags[i])]
        viz_gt_extrinsic = gt_extrinsic if bool(getattr(su_cfg, "viz_apply_glb_init_transform", True)) else None
        p_d = os.path.join(save_dir, f"{scene_name}_disappeared.glb")
        p_a = os.path.join(save_dir, f"{scene_name}_appeared.glb")
        p_c = os.path.join(save_dir, f"{scene_name}_change_combined.glb")
        try:
            r1 = export_disappeared_glb(
                disappeared_objs, viz_gt_extrinsic, p_d,
                color=tuple(su_cfg.viz_color_disappeared),  # type: ignore[arg-type]
            )
            if r1: paths["disappeared_glb"] = r1
        except Exception as e:
            logger.warning(f"disappeared GLB failed: {e}", exc_info=True)
        try:
            r2 = export_appeared_glb(
                appeared_objects, viz_gt_extrinsic, p_a,
                color=tuple(su_cfg.viz_color_appeared),  # type: ignore[arg-type]
                per_object_colors=True,
            )
            if r2: paths["appeared_glb"] = r2
        except Exception as e:
            logger.warning(f"appeared GLB failed: {e}", exc_info=True)
        try:
            r3 = export_change_combined_glb(
                disappeared_objects=disappeared_objs,
                appeared_objects=appeared_objects,
                alive_objects=alive_objs if su_cfg.viz_glb_with_alive_context else None,
                gt_extrinsic=viz_gt_extrinsic,
                save_path=p_c,
                color_disappeared=tuple(su_cfg.viz_color_disappeared),  # type: ignore[arg-type]
                color_appeared=tuple(su_cfg.viz_color_appeared),        # type: ignore[arg-type]
                color_alive=tuple(su_cfg.viz_color_alive_context),      # type: ignore[arg-type]
                with_alive=bool(su_cfg.viz_glb_with_alive_context),
                appeared_per_object_colors=True,
            )
            if r3: paths["change_combined_glb"] = r3
        except Exception as e:
            logger.warning(f"combined GLB failed: {e}", exc_info=True)

    logger.info(f"[scene_writer] wrote {len(paths)} artifacts under {save_dir}")
    return paths
