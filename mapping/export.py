"""
mapping/export.py
=================
Object-centric GLB, RGB GLB, Object Nodes JSON, PLY 내보내기.

산출물
------
- object-centric GLB : 객체별 고유 색상 3D 포인트 + 카메라 위치
- RGB GLB            : 원본 RGB 색상 포인트 클라우드
- object nodes JSON  : multi-view consistent ID, bbox, feature, 관측 이력
- PLY                : Open3D 포인트 클라우드
"""

import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import cv2

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial.transform import Rotation

import torch

logger = logging.getLogger(__name__)

# ── 8-dim feature → RGB 변환용 고정 프로젝션 행렬 ──────────────────────────────
_RNG = np.random.RandomState(42)
_FEAT_TO_RGB = _RNG.randn(8, 3).astype(np.float32)  # (8, 3)


# ── 숫자 mesh 생성 (3D 텍스트 대용) ─────────────────────────────────────────

# 각 숫자의 세그먼트 정의 (7-segment 방식)
#  _0_
# |1  |2
#  _3_
# |4  |5
#  _6_
_DIGIT_SEGMENTS = {
    0: [0, 1, 2, 4, 5, 6],
    1: [2, 5],
    2: [0, 2, 3, 4, 6],
    3: [0, 2, 3, 5, 6],
    4: [1, 2, 3, 5],
    5: [0, 1, 3, 5, 6],
    6: [0, 1, 3, 4, 5, 6],
    7: [0, 2, 5],
    8: [0, 1, 2, 3, 4, 5, 6],
    9: [0, 1, 2, 3, 5, 6],
}


def _create_segment_mesh(
    seg_id: int, w: float, h: float, thickness: float,
) -> trimesh.Trimesh:
    """7-segment 중 하나를 box mesh로 생성."""
    hw = w * 0.5
    hh = h * 0.5
    t = thickness

    # segment 위치/크기 정의
    if seg_id == 0:  # top horizontal
        return trimesh.creation.box([w * 0.8, t, t], transform=trimesh.transformations.translation_matrix([0, hh, 0]))
    elif seg_id == 1:  # upper left vertical
        return trimesh.creation.box([t, h * 0.4, t], transform=trimesh.transformations.translation_matrix([-hw, hh * 0.5, 0]))
    elif seg_id == 2:  # upper right vertical
        return trimesh.creation.box([t, h * 0.4, t], transform=trimesh.transformations.translation_matrix([hw, hh * 0.5, 0]))
    elif seg_id == 3:  # middle horizontal
        return trimesh.creation.box([w * 0.8, t, t], transform=trimesh.transformations.translation_matrix([0, 0, 0]))
    elif seg_id == 4:  # lower left vertical
        return trimesh.creation.box([t, h * 0.4, t], transform=trimesh.transformations.translation_matrix([-hw, -hh * 0.5, 0]))
    elif seg_id == 5:  # lower right vertical
        return trimesh.creation.box([t, h * 0.4, t], transform=trimesh.transformations.translation_matrix([hw, -hh * 0.5, 0]))
    elif seg_id == 6:  # bottom horizontal
        return trimesh.creation.box([w * 0.8, t, t], transform=trimesh.transformations.translation_matrix([0, -hh, 0]))


def _create_number_mesh(
    number: int, height: float = 0.04,
) -> Optional[trimesh.Trimesh]:
    """정수를 7-segment 3D mesh로 생성."""
    digits = list(str(number))
    w = height * 0.6
    thickness = height * 0.08
    spacing = w * 1.3

    meshes = []
    total_w = len(digits) * spacing
    start_x = -total_w / 2 + spacing / 2

    for i, ch in enumerate(digits):
        d = int(ch)
        segs = _DIGIT_SEGMENTS.get(d, [])
        for seg_id in segs:
            seg = _create_segment_mesh(seg_id, w, height, thickness)
            seg.apply_translation([start_x + i * spacing, 0, 0])
            meshes.append(seg)

    if not meshes:
        return None
    return trimesh.util.concatenate(meshes)


# ── GLB 유틸 (standalone_gt_point_fusion.py 기반) ─────────────────────────────

def _get_opengl_matrix() -> np.ndarray:
    m = np.eye(4)
    m[1, 1] = -1
    m[2, 2] = -1
    return m


def _transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts)
    init_shp = pts.shape[:-1]
    T_t = T.swapaxes(-1, -2)
    result = pts @ T_t[..., :-1, :] + T_t[..., -1:, :]
    return result[..., :pts.shape[-1]].reshape(*init_shp, pts.shape[-1])


def _compute_camera_faces(cone: trimesh.Trimesh) -> np.ndarray:
    nv = len(cone.vertices)
    faces_list = []
    for face in cone.faces:
        if 0 in face:
            continue
        v1, v2, v3 = face
        o1, o2, o3 = face + nv
        p1, p2, p3 = face + 2 * nv
        faces_list.extend([
            (v1, v2, o2), (v1, o1, v3), (o3, v2, v3),
            (v1, v2, p2), (v1, p1, v3), (p3, v2, v3),
        ])
    faces_list += [(v3, v2, v1) for v1, v2, v3 in faces_list]
    return np.array(faces_list)


def _add_camera_to_scene(
    scene: trimesh.Scene,
    cam_to_world: np.ndarray,
    color: tuple,
    scene_scale: float,
) -> None:
    cam_w = scene_scale * 0.05
    cam_h = scene_scale * 0.1
    rot45 = np.eye(4)
    rot45[:3, :3] = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    rot45[2, 3] = -cam_h
    opengl = _get_opengl_matrix()
    full_T = cam_to_world @ opengl @ rot45
    cone = trimesh.creation.cone(cam_w, cam_h, sections=4)
    sl_rot = np.eye(4)
    sl_rot[:3, :3] = Rotation.from_euler("z", 2, degrees=True).as_matrix()
    verts = np.concatenate([
        cone.vertices,
        0.95 * cone.vertices,
        _transform_points(sl_rot, cone.vertices),
    ])
    verts_tf = _transform_points(full_T, verts)
    mesh = trimesh.Trimesh(vertices=verts_tf, faces=_compute_camera_faces(cone))
    mesh.visual.face_colors[:, :3] = color
    scene.add_geometry(mesh)


def _build_glb_scene(
    vertices: np.ndarray,
    colors: np.ndarray,
    gt_extrinsic: np.ndarray,
) -> trimesh.Scene:
    """
    포인트 + 카메라 → trimesh.Scene.

    Parameters
    ----------
    vertices     : (P, 3) 월드 좌표
    colors       : (P, 3) uint8 색상
    gt_extrinsic : (S, 3, 4) GT extrinsic (cam2world[:3,:4])
    """
    if vertices.size == 0:
        vertices = np.array([[1, 0, 0]], dtype=np.float32)
        colors = np.array([[255, 255, 255]], dtype=np.uint8)
        scene_scale = 1.0
    else:
        lo = np.percentile(vertices, 5, axis=0)
        hi = np.percentile(vertices, 95, axis=0)
        scene_scale = float(np.linalg.norm(hi - lo))

    scene_3d = trimesh.Scene()
    scene_3d.add_geometry(trimesh.PointCloud(vertices=vertices, colors=colors))

    # 카메라 trajectory 시각화 (비활성화)
    # colormap = matplotlib.colormaps.get_cmap("gist_rainbow")
    # for i in range(num_cams):
    #     cam_to_world = np.linalg.inv(ext4x4[i])
    #     rgba = colormap(i / max(num_cams, 1))
    #     color = tuple(int(255 * x) for x in rgba[:3])
    #     _add_camera_to_scene(scene_3d, cam_to_world, color, scene_scale)

    # 초기 뷰 정렬 (ext4x4 필요)
    num_cams = len(gt_extrinsic)
    ext4x4 = np.zeros((num_cams, 4, 4))
    ext4x4[:, :3, :4] = gt_extrinsic
    ext4x4[:, 3, 3] = 1
    opengl = _get_opengl_matrix()
    align_rot = np.eye(4)
    align_rot[:3, :3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    init_T = np.linalg.inv(ext4x4[0]) @ opengl @ align_rot
    scene_3d.apply_transform(init_T)

    return scene_3d


# ── Object-Centric GLB ───────────────────────────────────────────────────────

def _create_line_cylinder(p0, p1, radius=0.008, color=(255, 230, 0)):
    """두 점 사이 얇은 원기둥 (엣지 라인용) 메쉬 생성."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    direction = p1 - p0
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        return None
    cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=8)
    # 기본 방향 z축 → p0→p1 방향으로 회전
    z_axis = np.array([0.0, 0.0, 1.0])
    dir_norm = direction / length
    axis = np.cross(z_axis, dir_norm)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-6:
        # 이미 정렬 혹은 정반대
        if dir_norm[2] < 0:
            R = trimesh.transformations.rotation_matrix(np.pi, [1.0, 0.0, 0.0])
        else:
            R = np.eye(4)
    else:
        angle = float(np.arccos(np.clip(np.dot(z_axis, dir_norm), -1.0, 1.0)))
        R = trimesh.transformations.rotation_matrix(angle, axis / axis_norm)
    cyl.apply_transform(R)
    cyl.apply_translation((p0 + p1) / 2.0)
    cyl.visual.face_colors[:, :3] = np.array(color, dtype=np.uint8)
    return cyl


def export_object_glb(
    objects: List[Dict],
    gt_extrinsic: np.ndarray,
    save_path: str,
    relation_edges: Optional[List[Tuple]] = None,
) -> None:
    """
    객체별 고유 색상(inst_color)으로 구분된 object-centric GLB.
    각 object의 중점에 sphere 마커 + (옵션) relation 엣지 라인 추가.

    Parameters
    ----------
    relation_edges : list of tuples. 다음 두 형식 모두 허용:
        - (src_idx, tgt_idx)                         → 기본 노랑색
        - (src_idx, tgt_idx, relation_name)          → semantic relation별 색상
        - (src_idx, tgt_idx, (R,G,B))                → 명시 색상
    """
    all_points, all_colors = [], []

    for obj in objects:
        pts = np.asarray(obj["pcd"].points)
        if len(pts) == 0:
            continue
        all_points.append(pts)
        # inst_color (0~1 float) → uint8
        color_uint8 = (np.array(obj["inst_color"]) * 255).astype(np.uint8)
        all_colors.append(np.tile(color_uint8, (len(pts), 1)))

    if not all_points:
        logger.warning("No points to export for object GLB")
        return

    vertices = np.concatenate(all_points).astype(np.float32)
    colors = np.concatenate(all_colors).astype(np.uint8)

    scene = _build_glb_scene(vertices, colors, gt_extrinsic)

    # init_T 계산 (scene에 적용된 것과 동일)
    num_cams = len(gt_extrinsic)
    ext4x4 = np.zeros((num_cams, 4, 4))
    ext4x4[:, :3, :4] = gt_extrinsic
    ext4x4[:, 3, 3] = 1
    opengl = _get_opengl_matrix()
    align_rot = np.eye(4)
    align_rot[:3, :3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    init_T = np.linalg.inv(ext4x4[0]) @ opengl @ align_rot

    # 각 객체 중점에 sphere + ID 번호 추가 (init_T 변환 적용)
    # 라벨은 obj["index"] (canonical id, nodes.json/마스크 파일명과 동일).
    # enumerate 위치를 쓰면 Stage 1 remove로 리스트가 줄어들 때 어긋남.
    centroid_by_idx: Dict[int, np.ndarray] = {}
    for enum_pos, obj in enumerate(objects):
        pts = np.asarray(obj["pcd"].points)
        if len(pts) == 0:
            continue
        label_id = int(obj.get("index", enum_pos))
        centroid = pts.mean(axis=0)
        centroid_h = np.append(centroid, 1.0)
        centroid_t = (init_T @ centroid_h)[:3]
        centroid_by_idx[label_id] = centroid_t
        color_uint8 = (np.array(obj["inst_color"]) * 255).astype(np.uint8)

        # Sphere 마커
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.03)
        sphere.apply_translation(centroid_t)
        sphere.visual.face_colors[:, :3] = color_uint8
        scene.add_geometry(sphere)

        # ID 숫자 (sphere 위에 배치) — canonical index 사용
        text_mesh = _create_number_mesh(label_id, height=0.04)
        if text_mesh is not None:
            text_mesh.apply_translation(centroid_t + np.array([0, 0.05, 0]))
            text_mesh.visual.face_colors[:, :3] = color_uint8
            scene.add_geometry(text_mesh)

    # Relation 엣지 — color-coded cylinder (relation별 or default 노랑)
    if relation_edges:
        try:
            from mapping.semantic_edges import RELATION_COLORS
        except Exception:
            RELATION_COLORS = {}
        n_drawn = 0
        for edge in relation_edges:
            if len(edge) == 2:
                src, tgt = edge
                color = (255, 230, 0)
            elif len(edge) == 3:
                src, tgt, third = edge
                if isinstance(third, str):
                    color = RELATION_COLORS.get(third.lower(), (255, 230, 0))
                elif isinstance(third, (tuple, list)) and len(third) == 3:
                    color = tuple(int(c) for c in third)
                else:
                    color = (255, 230, 0)
            else:
                continue
            p0 = centroid_by_idx.get(int(src))
            p1 = centroid_by_idx.get(int(tgt))
            if p0 is None or p1 is None:
                continue
            line = _create_line_cylinder(p0, p1, radius=0.008, color=color)
            if line is not None:
                scene.add_geometry(line)
                n_drawn += 1
        logger.info(f"Relation edges drawn in GLB: {n_drawn}/{len(relation_edges)}")

    scene.export(file_obj=save_path)
    logger.info(f"Object-centric GLB → {save_path}")


def export_object_voxel_mesh_glb(
    objects: List[Dict],
    gt_extrinsic: np.ndarray,
    save_path: str,
    cube_size: float = 0.01,
) -> None:
    """
    객체 point cloud를 surface reconstruction 없이 cube mesh로 시각화한다.

    각 예측 point를 같은 크기의 작은 box로 바꾸는 표현 방식이다. Poisson,
    alpha-shape, smoothing, hole filling 등 새 표면을 추정하는 처리는 하지 않는다.
    """
    half = float(cube_size) * 0.5
    if half <= 0:
        raise ValueError("cube_size must be positive")

    base_offsets = np.array(
        [
            [-half, -half, -half],
            [ half, -half, -half],
            [ half,  half, -half],
            [-half,  half, -half],
            [-half, -half,  half],
            [ half, -half,  half],
            [ half,  half,  half],
            [-half,  half,  half],
        ],
        dtype=np.float32,
    )
    base_faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [1, 5, 6], [1, 6, 2],
            [2, 6, 7], [2, 7, 3],
            [3, 7, 4], [3, 4, 0],
        ],
        dtype=np.int64,
    )

    scene = trimesh.Scene()
    total_voxels = 0
    for obj_idx, obj in enumerate(objects):
        pts = np.asarray(obj["pcd"].points, dtype=np.float32)
        if len(pts) == 0:
            continue

        vertices = (pts[:, None, :] + base_offsets[None, :, :]).reshape(-1, 3)
        faces = (
            base_faces[None, :, :] + (np.arange(len(pts), dtype=np.int64)[:, None, None] * 8)
        ).reshape(-1, 3)

        color = (np.asarray(obj.get("inst_color", [0.8, 0.8, 0.8])) * 255).astype(np.uint8)
        face_colors = np.tile(np.append(color[:3], 255), (len(faces), 1))
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        mesh.visual.face_colors = face_colors
        scene.add_geometry(mesh, geom_name=f"obj_{int(obj.get('index', obj_idx)):04d}_voxels")
        total_voxels += len(pts)

    if total_voxels == 0:
        logger.warning("No points to export for voxel mesh GLB")
        return

    num_cams = len(gt_extrinsic)
    ext4x4 = np.zeros((num_cams, 4, 4))
    ext4x4[:, :3, :4] = gt_extrinsic
    ext4x4[:, 3, 3] = 1
    opengl = _get_opengl_matrix()
    align_rot = np.eye(4)
    align_rot[:3, :3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    init_T = np.linalg.inv(ext4x4[0]) @ opengl @ align_rot
    scene.apply_transform(init_T)

    scene.export(file_obj=save_path, file_type="glb")
    logger.info(
        f"Object voxel-mesh GLB → {save_path} "
        f"(voxels={total_voxels}, cube_size={cube_size:.4f})"
    )


def export_scene_tsdf_mesh_glb(
    objects: List[Dict],
    mask_object_map: Dict,
    image_paths: List[str],
    images_rgb_list: List[Optional[np.ndarray]],
    gt_depth: np.ndarray,
    gt_extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    save_path: str,
    image_size: Tuple[int, int],
    voxel_length: float = 0.015,
    sdf_trunc: float = 0.06,
    depth_trunc: float = 6.0,
    color_mode: str = "rgb_with_objects",
) -> None:
    """
    전체 RGB-D를 TSDF fusion하여 scene triangle mesh를 저장한다.

    GT mesh는 사용하지 않는다. 배경은 RGB-D color로 남기고, SGGT가 예측한
    object mask pixel만 해당 object의 instance color로 칠한 뒤 fusion한다.
    """
    if len(gt_depth) == 0:
        logger.warning("No depth frames to export TSDF mesh")
        return

    width, height = int(image_size[0]), int(image_size[1])
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    o3d_intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)

    obj_id_to_color = {}
    for obj in objects:
        obj_id_to_color[obj.get("id")] = (
            np.asarray(obj.get("inst_color", [0.8, 0.8, 0.8]))[:3] * 255.0
        ).astype(np.uint8)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(voxel_length),
        sdf_trunc=float(sdf_trunc),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    n_integrated = 0
    for frame_idx in range(len(gt_depth)):
        rgb = images_rgb_list[frame_idx] if frame_idx < len(images_rgb_list) else None
        if rgb is None:
            img_bgr = cv2.imread(image_paths[frame_idx], cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            if (rgb.shape[1], rgb.shape[0]) != (width, height):
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        else:
            rgb = rgb.copy()

        if color_mode == "rgb_with_objects":
            entries = mask_object_map.get(frame_idx, [])
            for entry in entries:
                if len(entry) < 2:
                    continue
                mask, obj_id = entry[0], entry[1]
                color = obj_id_to_color.get(obj_id)
                if color is None:
                    continue
                if mask.shape[:2] != rgb.shape[:2]:
                    mask = cv2.resize(
                        mask.astype(np.uint8),
                        (rgb.shape[1], rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                rgb[mask] = color

        depth = gt_depth[frame_idx].astype(np.float32)
        if depth.shape[:2] != (height, width):
            depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
        depth[~np.isfinite(depth)] = 0.0

        color_o3d = o3d.geometry.Image(np.ascontiguousarray(rgb.astype(np.uint8)))
        depth_o3d = o3d.geometry.Image(np.ascontiguousarray(depth))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d,
            depth_o3d,
            depth_scale=1.0,
            depth_trunc=float(depth_trunc),
            convert_rgb_to_intensity=False,
        )

        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :4] = gt_extrinsic[frame_idx].astype(np.float64)
        w2c = np.linalg.inv(c2w)
        volume.integrate(rgbd, o3d_intrinsic, w2c)
        n_integrated += 1

    mesh_o3d = volume.extract_triangle_mesh()
    mesh_o3d.compute_vertex_normals()
    if len(mesh_o3d.vertices) == 0 or len(mesh_o3d.triangles) == 0:
        logger.warning("TSDF mesh export produced an empty mesh")
        return

    vertices = np.asarray(mesh_o3d.vertices, dtype=np.float64)
    faces = np.asarray(mesh_o3d.triangles, dtype=np.int64)
    colors = np.asarray(mesh_o3d.vertex_colors)
    if colors.size == 0:
        vertex_colors = np.tile(np.array([180, 180, 180, 255], dtype=np.uint8), (len(vertices), 1))
    else:
        vertex_colors = (np.clip(colors, 0.0, 1.0) * 255).astype(np.uint8)
        vertex_colors = np.concatenate(
            [vertex_colors[:, :3], np.full((len(vertex_colors), 1), 255, dtype=np.uint8)],
            axis=1,
        )

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual.vertex_colors = vertex_colors

    num_cams = len(gt_extrinsic)
    ext4x4 = np.zeros((num_cams, 4, 4))
    ext4x4[:, :3, :4] = gt_extrinsic
    ext4x4[:, 3, 3] = 1
    opengl = _get_opengl_matrix()
    align_rot = np.eye(4)
    align_rot[:3, :3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    init_T = np.linalg.inv(ext4x4[0]) @ opengl @ align_rot
    mesh.apply_transform(init_T)

    scene = trimesh.Scene(mesh)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    scene.export(file_obj=save_path, file_type="glb")
    logger.info(
        f"Scene TSDF mesh GLB → {save_path} "
        f"(frames={n_integrated}, vertices={len(vertices)}, "
        f"triangles={len(faces)}, voxel_length={voxel_length:.4f})"
    )


# ── RGB GLB ───────────────────────────────────────────────────────────────────

def export_rgb_glb(
    objects: List[Dict],
    gt_extrinsic: np.ndarray,
    save_path: str,
) -> None:
    """원본 RGB 색상 포인트 클라우드 GLB."""
    all_points, all_colors = [], []

    for obj in objects:
        pts = np.asarray(obj["pcd"].points)
        cols = np.asarray(obj["pcd"].colors)
        if len(pts) == 0:
            continue
        all_points.append(pts)
        all_colors.append((cols * 255).astype(np.uint8))

    if not all_points:
        logger.warning("No points to export for RGB GLB")
        return

    vertices = np.concatenate(all_points).astype(np.float32)
    colors = np.concatenate(all_colors).astype(np.uint8)

    scene = _build_glb_scene(vertices, colors, gt_extrinsic)
    scene.export(file_obj=save_path)
    logger.info(f"RGB GLB → {save_path}")


# ── PLY ───────────────────────────────────────────────────────────────────────

def export_pcd(
    objects: List[Dict],
    save_path: str,
    use_inst_color: bool = True,
) -> None:
    """Open3D PLY 포인트 클라우드 저장."""
    all_points, all_colors = [], []

    for obj in objects:
        pts = np.asarray(obj["pcd"].points)
        if len(pts) == 0:
            continue
        all_points.append(pts)
        if use_inst_color:
            all_colors.append(np.tile(obj["inst_color"], (len(pts), 1)))
        else:
            all_colors.append(np.asarray(obj["pcd"].colors))

    if not all_points:
        return

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.concatenate(all_points))
    pcd.colors = o3d.utility.Vector3dVector(np.concatenate(all_colors))
    o3d.io.write_point_cloud(save_path, pcd)
    logger.info(f"PLY → {save_path}")


# ── Object Nodes JSON ─────────────────────────────────────────────────────────

def export_object_nodes(
    objects: List[Dict],
    save_path: str,
) -> None:
    """
    Object nodes JSON 내보내기.

    각 객체의 multi-view consistent ID, 관측 이력, bbox, feature 벡터 포함.
    """
    nodes = []

    for idx, obj in enumerate(objects):
        node = {
            "index": idx,
            "id": str(obj["id"]),
            "num_detections": obj["num_detections"],
            "n_points": obj["n_points"],
            "frame_indices": obj["frame_indices"],
            "class_name": obj["class_name"],
            "inst_color": obj["inst_color"].tolist(),
        }

        # Bbox
        bbox = obj.get("bbox")
        if bbox is not None:
            node["bbox_min"] = np.asarray(bbox.min_bound).tolist()
            node["bbox_max"] = np.asarray(bbox.max_bound).tolist()
        else:
            node["bbox_min"] = None
            node["bbox_max"] = None

        # IGGT feature
        node["iggt_ft"] = obj["iggt_ft"].cpu().numpy().tolist()

        nodes.append(node)

    output = {
        "num_objects": len(nodes),
        "objects": nodes,
    }

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info(f"Object nodes JSON → {save_path}  ({len(nodes)} objects)")


# ── Per-Frame Mask Visualization ─────────────────────────────────────────────

def _feat_to_rgb(feat: np.ndarray) -> np.ndarray:
    """8-dim L2-normalized feature → RGB uint8 (3,)."""
    proj = feat @ _FEAT_TO_RGB  # (3,)
    # sigmoid → [0, 1] → uint8
    rgb = 1.0 / (1.0 + np.exp(-proj))
    return (rgb * 255).astype(np.uint8)


def save_frame_mask_vis(
    image_rgb: np.ndarray,
    masks: np.ndarray,
    iggt_fts: List[torch.Tensor],
    frame_idx: int,
    save_dir: str,
    alpha: float = 0.5,
) -> None:
    """
    프레임별 SAM mask를 대표 IGGT feature 색상으로 시각화하여 저장.

    Parameters
    ----------
    image_rgb  : (H, W, 3) uint8 원본 이미지
    masks      : list/array of (H, W) bool masks
    iggt_fts   : 각 mask의 대표 feature (8-dim tensor)
    frame_idx  : 프레임 번호 (파일명용)
    save_dir   : 저장 디렉토리
    alpha      : 원본 이미지와 mask 색상 혼합 비율 (0=원본, 1=mask 색상만)
    """
    os.makedirs(save_dir, exist_ok=True)

    canvas = image_rgb.copy().astype(np.float32)

    for mask, ft in zip(masks, iggt_fts):
        ft_np = ft.cpu().numpy() if isinstance(ft, torch.Tensor) else ft
        color = _feat_to_rgb(ft_np).astype(np.float32)  # (3,)
        canvas[mask] = canvas[mask] * (1 - alpha) + color * alpha

    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    save_path = os.path.join(save_dir, f"frame_{frame_idx:04d}.png")
    plt.imsave(save_path, canvas)
    logger.debug(f"Mask vis → {save_path}")


def save_frame_raw_masks(
    image_rgb: np.ndarray,
    masks: np.ndarray,
    frame_idx: int,
    save_dir: str,
    alpha: float = 0.5,
) -> None:
    """
    프레임별 SAM raw mask를 랜덤 색상으로 시각화하여 저장.
    """
    os.makedirs(save_dir, exist_ok=True)

    canvas = image_rgb.copy().astype(np.float32)
    rng = np.random.RandomState(frame_idx)

    for mask in masks:
        color = rng.randint(50, 255, size=3).astype(np.float32)
        canvas[mask] = canvas[mask] * (1 - alpha) + color * alpha

    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    save_path = os.path.join(save_dir, f"frame_{frame_idx:04d}.png")
    plt.imsave(save_path, canvas)


# ── Final Object Mask Visualization ──────────────────────────────────────────

def _draw_index_on_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    index: int,
    color: np.ndarray,
) -> None:
    """mask 중심에 index 숫자를 OpenCV로 렌더링."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return
    cy, cx = int(ys.mean()), int(xs.mean())
    text = str(index)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    tx = cx - tw // 2
    ty = cy + th // 2
    cv2.putText(canvas, text, (tx, ty), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, (tx, ty), font, scale, color.tolist(), thickness, cv2.LINE_AA)


def save_object_masks(
    mask_object_map: Dict,
    objects: List[Dict],
    images_rgb: np.ndarray,
    save_dir: str,
    alpha: float = 0.5,
) -> None:
    """
    최종 3D object에 대응되는 mask를 프레임별로 시각화 저장.

    Parameters
    ----------
    mask_object_map : {frame_idx: [(mask, object_id), ...]}
    objects         : 최종 object 리스트
    images_rgb      : (S, H, W, 3) uint8
    save_dir        : 저장 디렉토리
    alpha           : mask 색상 혼합 비율
    """
    os.makedirs(save_dir, exist_ok=True)

    # 최종 object id → index + color 매핑
    obj_id_to_info = {}
    for idx, obj in enumerate(objects):
        obj_id = obj["id"]
        color_uint8 = (np.array(obj["inst_color"]) * 255).astype(np.uint8)
        obj_id_to_info[obj_id] = {"index": idx, "color": color_uint8}

    num_frames = len(images_rgb)
    for frame_idx in range(num_frames):
        canvas = images_rgb[frame_idx].copy()

        entries = mask_object_map.get(frame_idx, [])
        if not entries:
            continue

        canvas_f = canvas.astype(np.float32)

        for entry in entries:
            mask, obj_id = entry[0], entry[1]
            info = obj_id_to_info.get(obj_id)
            if info is None:
                continue  # 필터/병합으로 제거된 object
            color = info["color"].astype(np.float32)
            canvas_f[mask] = canvas_f[mask] * (1 - alpha) + color * alpha

        canvas = np.clip(canvas_f, 0, 255).astype(np.uint8)

        for entry in entries:
            mask, obj_id = entry[0], entry[1]
            info = obj_id_to_info.get(obj_id)
            if info is None:
                continue
            _draw_index_on_mask(canvas, mask, info["index"], info["color"])

        save_path = os.path.join(save_dir, f"frame_{frame_idx:04d}.png")
        cv2.imwrite(save_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    logger.info(f"Object masks → {save_dir}  ({len(obj_id_to_info)} objects)")
