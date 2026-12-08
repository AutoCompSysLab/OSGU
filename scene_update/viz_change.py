"""disappeared / appeared GLB 시각화 — ``{scene}_objects.glb`` 와 동일 스타일의
point-cloud GLB.

- disappeared: before object pcd 를 빨간색으로 덮어 색칠
- appeared:    new object pcd 를 객체별 서로 다른 색으로 색칠
- combined:    둘 다 한 scene 에 (옵션: alive 회색 컨텍스트)

좌표계 정합: ``mapping/export.py:export_object_glb`` 와 동일한
``init_T = inv(ext[0]) @ OpenGL @ Y180`` 적용 → 기존 다른 GLB 와 정렬됨.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _get_opengl_matrix() -> np.ndarray:
    return np.array(
        [
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )


def _compute_init_T(gt_extrinsic: Optional[np.ndarray]) -> np.ndarray:
    if gt_extrinsic is None or len(gt_extrinsic) == 0:
        return np.eye(4, dtype=np.float64)
    from scipy.spatial.transform import Rotation

    e = np.asarray(gt_extrinsic[0], dtype=np.float64)
    e4 = np.eye(4, dtype=np.float64)
    e4[:3, :4] = e if e.shape == (3, 4) else e[:3, :4]
    align_rot = np.eye(4)
    align_rot[:3, :3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    return np.linalg.inv(e4) @ _get_opengl_matrix() @ align_rot


def _build_glb_pointcloud_scene(
    groups: List[Tuple[np.ndarray, Tuple[int, int, int]]],   # [(pts (N,3), rgb_u8), ...]
    init_T: np.ndarray,
) -> "trimesh.Scene":
    """여러 (pts, single_color) 그룹을 trimesh PointCloud Scene 으로."""
    import trimesh

    scene = trimesh.Scene()
    for pts, rgb in groups:
        if pts is None or len(pts) == 0:
            continue
        pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
        pts_w = (init_T @ pts_h.T).T[:, :3].astype(np.float32)
        colors = np.tile(np.array([rgb[0], rgb[1], rgb[2], 255], dtype=np.uint8),
                         (pts_w.shape[0], 1))
        pc = trimesh.points.PointCloud(vertices=pts_w, colors=colors)
        scene.add_geometry(pc)
    return scene


def _color_for_appeared_obj(obj: Dict[str, Any], idx: int) -> Tuple[int, int, int]:
    """Stable, high-contrast color for each appeared object."""
    inst = obj.get("inst_color") if isinstance(obj, dict) else None
    if inst is not None:
        arr = np.asarray(inst, dtype=np.float32).reshape(-1)
        if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
            if float(arr[:3].max()) <= 1.0:
                arr = arr * 255.0
            rgb = np.clip(arr[:3], 0, 255).astype(np.uint8)
            # Avoid near-black random colors in the GLB.
            if int(rgb.sum()) > 90:
                return int(rgb[0]), int(rgb[1]), int(rgb[2])

    palette = [
        (30, 200, 50),
        (50, 130, 240),
        (245, 160, 35),
        (190, 80, 220),
        (20, 190, 190),
        (235, 80, 100),
        (150, 190, 40),
        (250, 215, 60),
        (120, 110, 245),
        (235, 110, 35),
    ]
    return palette[int(idx) % len(palette)]


def _extract_pts_from_obj(obj: Any) -> Optional[np.ndarray]:
    """obj 가 dict-with-pcd 든, BeforeObject 처럼 raw_node 의 pcd 가 없든 처리.

    appeared 객체: obj["pcd"] (open3d PointCloud)
    disappeared 객체 (BeforeObject): pcd 가 직접 없음 → gaussians 의 mu 들로 대체.
    """
    # appeared style
    if isinstance(obj, dict) and obj.get("pcd") is not None:
        try:
            return np.asarray(obj["pcd"].points, dtype=np.float32)
        except Exception:
            pass
    # BeforeObject — gaussians mu 들로 표현 (pcd 가 별도 저장 안 됐을 때)
    gaussians = None
    if hasattr(obj, "gaussians"):
        gaussians = obj.gaussians  # BeforeObject
    elif isinstance(obj, dict):
        gaussians = obj.get("gaussians")
    if gaussians:
        pts = []
        for g in gaussians:
            mu = g.get("mu") if isinstance(g, dict) else None
            if mu is None:
                continue
            pts.append(np.asarray(mu, dtype=np.float32).reshape(3))
            # samples 도 있으면 추가 (점밀도 ↑)
            samples = g.get("samples") if isinstance(g, dict) else None
            if samples:
                for s in samples:
                    xyz = s.get("xyz") if isinstance(s, dict) else None
                    if xyz is not None:
                        pts.append(np.asarray(xyz, dtype=np.float32).reshape(3))
        if pts:
            return np.stack(pts, axis=0)
    return None


def export_disappeared_glb(
    disappeared_objects: List[Any],
    gt_extrinsic: Optional[np.ndarray],
    save_path: str,
    color: Tuple[int, int, int] = (220, 30, 30),
) -> Optional[str]:
    init_T = _compute_init_T(gt_extrinsic)
    groups = []
    for o in disappeared_objects:
        pts = _extract_pts_from_obj(o)
        if pts is not None and len(pts) > 0:
            groups.append((pts, color))
    if not groups:
        logger.warning("[viz_change] no disappeared points to export")
        return None
    scene = _build_glb_pointcloud_scene(groups, init_T)
    import os
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    scene.export(save_path)
    logger.info(f"[viz_change] disappeared → {save_path} ({len(groups)} objs)")
    return save_path


def export_appeared_glb(
    appeared_objects: List[Dict[str, Any]],
    gt_extrinsic: Optional[np.ndarray],
    save_path: str,
    color: Tuple[int, int, int] = (30, 200, 50),
    per_object_colors: bool = True,
) -> Optional[str]:
    init_T = _compute_init_T(gt_extrinsic)
    groups = []
    for idx, o in enumerate(appeared_objects):
        pts = _extract_pts_from_obj(o)
        if pts is not None and len(pts) > 0:
            rgb = _color_for_appeared_obj(o, idx) if per_object_colors else color
            groups.append((pts, rgb))
    if not groups:
        logger.warning("[viz_change] no appeared points to export")
        return None
    scene = _build_glb_pointcloud_scene(groups, init_T)
    import os
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    scene.export(save_path)
    logger.info(f"[viz_change] appeared → {save_path} ({len(groups)} objs)")
    return save_path


def export_kgauss_vs_new_overlay_glb(
    *,
    before_objects: List[Any],
    new_world_points: np.ndarray,      # (N_frames, H, W, 3) — gt_world_points (변환 적용 후)
    new_image_paths: List[str],
    new_indices: Optional[List[int]] = None,    # 사용할 frame indices (None=전체)
    save_path: str,
    max_frames: Optional[int] = None,   # None → 전체 frame 사용
    pixel_stride: int = 5,
    sphere_radius: float = 0.03,
) -> Optional[str]:
    """K-Gauss 표현 + 새 시퀀스 3D projection 을 한 GLB 에 같이 시각화.

    좌표가 정합 됐으면 K-Gauss sphere 가 new pcd 표면 위에 정확히 얹혀 보임.
    안 맞으면 K-Gauss 가 new pcd 와 어긋나 보임 → coord 변환 버그 즉시 감지.

    Parameters
    ----------
    before_objects     : BeforeScene.objects — 각 객체의 inst_color + gaussians.mu 사용
    new_world_points   : new_data["gt_world_points"] — 이미 coord_align 적용된 world pts
    new_image_paths    : 같은 길이 list, RGB 색상 추출용
    new_indices        : 시각화할 frame indices. None → 균등 max_frames 개 자동 선택
    """
    import cv2
    try:
        import trimesh
    except Exception:
        logger.warning("[viz] trimesh 미설치 — kgauss_vs_new GLB skip")
        return None

    N = int(new_world_points.shape[0])
    if N == 0:
        logger.warning("[viz] new_world_points empty — overlay skip")
        return None

    # frame 선택 — max_frames=None 이면 전체 사용
    if new_indices is None:
        if max_frames is None or N <= max_frames:
            sel = list(range(N))
        else:
            sel = np.linspace(0, N - 1, num=max_frames, dtype=int).tolist()
    else:
        sel = list(new_indices) if max_frames is None else list(new_indices)[:max_frames]

    H = int(new_world_points.shape[1])
    W = int(new_world_points.shape[2])

    scene = trimesh.Scene()

    # ── (A) K-Gauss sphere mesh — 객체별 inst_color ─────────────────────────
    base_sphere = trimesh.creation.icosphere(subdivisions=1, radius=sphere_radius)
    base_v = np.asarray(base_sphere.vertices, dtype=np.float64)
    base_f = np.asarray(base_sphere.faces, dtype=np.int64)
    V = base_v.shape[0]

    all_v: List[np.ndarray] = []
    all_f: List[np.ndarray] = []
    all_c: List[np.ndarray] = []
    offset = 0
    n_gauss = 0
    for o in before_objects:
        inst = getattr(o, "inst_color", None)
        if inst is None and isinstance(o, dict):
            inst = o.get("inst_color")
        if inst is None:
            inst = (0.7, 0.7, 0.7)
        ic_u8 = np.array([int(inst[0] * 255), int(inst[1] * 255), int(inst[2] * 255), 255], dtype=np.uint8)
        gaussians = getattr(o, "gaussians", None)
        if gaussians is None and isinstance(o, dict):
            gaussians = o.get("gaussians")
        if not gaussians:
            continue
        for g in gaussians:
            mu = np.asarray(g["mu"] if isinstance(g, dict) else g, dtype=np.float64).reshape(3)
            v = base_v + mu
            f = base_f + offset
            all_v.append(v); all_f.append(f)
            all_c.append(np.tile(ic_u8, (V, 1)))
            offset += V
            n_gauss += 1
    if n_gauss > 0:
        scene.add_geometry(
            trimesh.Trimesh(
                vertices=np.concatenate(all_v, axis=0).astype(np.float32),
                faces=np.concatenate(all_f, axis=0).astype(np.int64),
                vertex_colors=np.concatenate(all_c, axis=0).astype(np.uint8),
                process=False,
            ),
            geom_name="k_gauss_mu",
        )

    # ── (B) new 시퀀스 pcd — RGB 색상 ──────────────────────────────────────
    pts_list: List[np.ndarray] = []
    col_list: List[np.ndarray] = []
    for fi in sel:
        if fi >= N or fi >= len(new_image_paths):
            continue
        wp = new_world_points[fi]
        # RGB 로드 + 같은 H, W 로 resize
        img = cv2.imread(new_image_paths[fi], cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[0] != H or img.shape[1] != W:
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
        # 다운샘플 + valid 필터
        wp_s = wp[::pixel_stride, ::pixel_stride]
        img_s = img[::pixel_stride, ::pixel_stride]
        valid = np.linalg.norm(wp_s, axis=-1) > 0
        pts_list.append(wp_s[valid].astype(np.float32))
        col_list.append(img_s[valid].astype(np.uint8))
    if pts_list:
        pts = np.concatenate(pts_list, axis=0)
        cols = np.concatenate(col_list, axis=0)
        rgba = np.concatenate([cols, np.full((len(cols), 1), 255, dtype=np.uint8)], axis=1)
        scene.add_geometry(
            trimesh.points.PointCloud(vertices=pts, colors=rgba),
            geom_name="new_pcd",
        )
    else:
        pts = np.zeros((0, 3))

    if n_gauss == 0 and len(pts) == 0:
        logger.warning("[viz] nothing to export (kgauss + new both empty)")
        return None

    import os as _os
    _os.makedirs(_os.path.dirname(save_path) or ".", exist_ok=True)
    scene.export(save_path)
    logger.info(
        f"[viz_change] k-gauss vs new overlay → {save_path} "
        f"(μ {n_gauss}, new pcd {len(pts):,}점, frames {len(sel)})"
    )
    return save_path


def export_change_combined_glb(
    *,
    disappeared_objects: List[Any],
    appeared_objects: List[Dict[str, Any]],
    alive_objects: Optional[List[Any]] = None,
    gt_extrinsic: Optional[np.ndarray] = None,
    save_path: str,
    color_disappeared: Tuple[int, int, int] = (220, 30, 30),
    color_appeared:    Tuple[int, int, int] = (30, 200, 50),
    color_alive:       Tuple[int, int, int] = (140, 140, 140),
    with_alive: bool = False,
    appeared_per_object_colors: bool = True,
) -> Optional[str]:
    init_T = _compute_init_T(gt_extrinsic)
    groups: List[Tuple[np.ndarray, Tuple[int, int, int]]] = []
    if with_alive and alive_objects:
        for o in alive_objects:
            pts = _extract_pts_from_obj(o)
            if pts is not None and len(pts) > 0:
                groups.append((pts, color_alive))
    for o in disappeared_objects:
        pts = _extract_pts_from_obj(o)
        if pts is not None and len(pts) > 0:
            groups.append((pts, color_disappeared))
    for idx, o in enumerate(appeared_objects):
        pts = _extract_pts_from_obj(o)
        if pts is not None and len(pts) > 0:
            rgb = (
                _color_for_appeared_obj(o, idx)
                if appeared_per_object_colors else color_appeared
            )
            groups.append((pts, rgb))
    if not groups:
        logger.warning("[viz_change] no points for combined GLB")
        return None
    scene = _build_glb_pointcloud_scene(groups, init_T)
    import os
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    scene.export(save_path)
    logger.info(
        f"[viz_change] combined → {save_path} | dis={len(disappeared_objects)} "
        f"app={len(appeared_objects)} alive_ctx={'on' if with_alive else 'off'}"
    )
    return save_path
