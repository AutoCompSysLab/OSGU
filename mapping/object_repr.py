"""Per-object K-Gaussian representation for SGGT.

각 ``global_objects[i]["pcd"]`` 를 K-means + per-cluster Gaussian (mu, Sigma)
mixture로 적합한다. concept-graphs 의 ``change_Detection_..._many.py`` /
``final_change_detection.py`` 안에서 nested 로 정의돼 있던 K-Gaussian 로직을
재사용 가능한 모듈 형태로 분리한 버전.

지원 모드
---------
- ``k_gaussian`` (기본): per-cluster (mu, Sigma, rgb, w) + per-gaussian RGB samples.
- ``k_ellipsoid``: ``k_gaussian`` 과 동일 fitting, **samples 저장만 끔**.
  (메모리만 줄어들고 형태 정보는 그대로)

다른 모드는 의도적으로 추가하지 않았다 (안전성 우선).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d

try:
    import trimesh  # type: ignore
    from scipy.spatial.transform import Rotation  # type: ignore

    _HAS_TRIMESH = True
except Exception:
    trimesh = None  # type: ignore
    Rotation = None  # type: ignore
    _HAS_TRIMESH = False

try:
    from sklearn.cluster import KMeans  # type: ignore

    _USE_SKLEARN = True
except Exception:
    KMeans = None  # type: ignore
    _USE_SKLEARN = False

try:
    from sklearn.mixture import GaussianMixture  # type: ignore

    _HAS_GMM = True
except Exception:
    GaussianMixture = None  # type: ignore
    _HAS_GMM = False

try:
    import torch  # only for fallback kmeans
except Exception:
    torch = None  # type: ignore

logger = logging.getLogger(__name__)

SUPPORTED_MODES = ("k_gaussian", "k_ellipsoid", "gmm")


# ─────────────────────────────────────────────────────────────────────────────
# Clustering
# ─────────────────────────────────────────────────────────────────────────────
def _torch_kmeans(X: np.ndarray, K: int, iters: int = 30, seed: int = 0) -> np.ndarray:
    """sklearn 없을 때 fallback (CUDA 있으면 GPU)."""
    if torch is None:
        # 마지막 fallback: 단순 random partition
        rng = np.random.default_rng(seed)
        return rng.integers(0, K, size=X.shape[0])

    torch.manual_seed(seed)
    x = torch.from_numpy(X).float()
    if torch.cuda.is_available():
        x = x.cuda()
    N = x.shape[0]
    idx = torch.randperm(N)[:K]
    centers = x[idx].clone()

    for _ in range(iters):
        d2 = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(dim=2)
        labels = torch.argmin(d2, dim=1)
        new_centers = []
        for k in range(K):
            m = labels == k
            if m.any():
                new_centers.append(x[m].mean(dim=0))
            else:
                new_centers.append(x[torch.randint(0, N, (1,)).item()])
        new_centers = torch.stack(new_centers, dim=0)
        if torch.allclose(new_centers, centers, atol=1e-4, rtol=0):
            centers = new_centers
            break
        centers = new_centers

    return labels.detach().cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Sampling utilities (samples_per_gaussian > 0 일 때만)
# ─────────────────────────────────────────────────────────────────────────────
def _filter_valid_points_basic(
    X: np.ndarray,
    C: Optional[np.ndarray],
    nn_min: int = 5,
    nn_radius: float = 0.03,
    rgb_min_norm: float = 0.05,
    rgb_white_eps: float = 0.02,
) -> np.ndarray:
    """RGB validity + local density 필터. 반환: (N,) bool mask."""
    N = X.shape[0]
    valid = np.ones((N,), dtype=bool)

    if C is not None:
        bad = np.any(~np.isfinite(C), axis=1)
        rgb_norm = np.linalg.norm(C, axis=1)
        too_dark = rgb_norm < rgb_min_norm
        too_white = np.linalg.norm(C - 1.0, axis=1) < rgb_white_eps
        valid &= ~(bad | too_dark | too_white)

    try:
        pcd_tmp = o3d.geometry.PointCloud()
        pcd_tmp.points = o3d.utility.Vector3dVector(X.astype(np.float64))
        kdt = o3d.geometry.KDTreeFlann(pcd_tmp)
        for i in range(N):
            if not valid[i]:
                continue
            _, idx, _ = kdt.search_radius_vector_3d(X[i].astype(np.float64), float(nn_radius))
            if (len(idx) - 1) < int(nn_min):
                valid[i] = False
    except Exception:
        pass

    return valid


def _robust_sample_rgb_points_for_cluster(
    X: np.ndarray,
    C: Optional[np.ndarray],
    mu: np.ndarray,
    M: int = 32,
    surface_quantile: float = 0.7,
    seed: int = 0,
    max_tries: int = 5,
    nn_min: int = 5,
    nn_radius: float = 0.03,
    store_rgb_uint8: bool = True,
) -> List[Dict[str, List[float]]]:
    """클러스터 표면에 가까운 대표 포인트 M개를 뽑아 [{xyz, rgb}, ...] 로 반환."""
    rng = np.random.default_rng(seed)
    if X is None or X.shape[0] == 0:
        return []

    valid = _filter_valid_points_basic(X, C, nn_min=nn_min, nn_radius=nn_radius)
    Xv = X[valid]
    Cv = C[valid] if C is not None else None
    if Xv.shape[0] == 0:
        Xv, Cv = X, C

    def _pack(xyz: np.ndarray, rgb: Optional[np.ndarray]) -> List[Dict[str, List[float]]]:
        xyz_store = xyz.astype(np.float16)
        if rgb is None:
            rgb_store = (
                np.full((xyz_store.shape[0], 3), 255, dtype=np.uint8)
                if store_rgb_uint8
                else np.ones((xyz_store.shape[0], 3), dtype=np.float16)
            )
        else:
            if store_rgb_uint8:
                rgb_store = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
            else:
                rgb_store = np.clip(rgb, 0.0, 1.0).astype(np.float16)
        return [
            {"xyz": xyz_store[i].tolist(), "rgb": rgb_store[i].tolist()}
            for i in range(xyz_store.shape[0])
        ]

    q = float(surface_quantile)
    for _ in range(int(max_tries)):
        d = np.linalg.norm(Xv - mu[None, :], axis=1)
        thr = np.quantile(d, q) if Xv.shape[0] >= 10 else d.min()
        cand = np.where(d >= thr)[0]
        if cand.size == 0:
            cand = np.arange(Xv.shape[0])

        w = d[cand].astype(np.float64)
        w = w - w.min() + 1e-12
        w = w / w.sum()

        replace = cand.size < M
        sel = rng.choice(cand, size=M, replace=replace, p=w)
        sx = Xv[sel]
        sc = Cv[sel] if Cv is not None else None
        if np.all(np.isfinite(sx)) and (sc is None or np.all(np.isfinite(sc))):
            return _pack(sx, sc)
        q = max(0.0, q - 0.15)

    ridx = rng.choice(Xv.shape[0], size=min(M, Xv.shape[0]), replace=(Xv.shape[0] < M))
    return _pack(Xv[ridx], Cv[ridx] if Cv is not None else None)


# ─────────────────────────────────────────────────────────────────────────────
# K-Gaussian fitting
# ─────────────────────────────────────────────────────────────────────────────
def _compute_gaussians_from_pcd(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float = 0.015,
    max_points_fit: int = 8000,
    k_min: int = 4,
    k_max: int = 32,
    pts_per_gaussian: int = 150,
    min_cluster_pts: int = 12,
    reg_covar: float = 1e-6,
    seed: int = 0,
    samples_per_gaussian: int = 32,
    surface_quantile: float = 0.7,
    nn_min: int = 5,
    nn_radius: float = 0.03,
    store_rgb_uint8: bool = True,
    use_gmm: bool = False,
    gmm_max_iter: int = 80,
) -> Tuple[List[Dict[str, Any]], int]:
    """단일 PCD를 K개 Gaussian mixture (K-means + per-cluster Σ) 로 표현.

    Returns
    -------
    gaussians : list of dict
        Each dict: ``{mu(3), Sigma(3x3), rgb(3), w, alpha, samples?}``
        (object_index / class_name / gaussian_index 는 호출 측에서 주입)
    used_points : int
    """
    if pcd is None or len(pcd.points) < 30:
        return [], 0

    pcd_ds = pcd.voxel_down_sample(voxel_size=voxel_size)
    if len(pcd_ds.points) < 30:
        return [], 0
    try:
        pcd_ds, _ = pcd_ds.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    except Exception:
        pass

    pts = np.asarray(pcd_ds.points)
    if pts.shape[0] < 30:
        return [], 0

    cols: Optional[np.ndarray] = None
    if hasattr(pcd_ds, "colors") and len(pcd_ds.colors) > 0:
        cols = np.asarray(pcd_ds.colors)

    N = pts.shape[0]
    if N > max_points_fit:
        rng = np.random.default_rng(seed)
        idx = rng.choice(N, size=max_points_fit, replace=False)
        pts_fit = pts[idx]
        cols_fit = cols[idx] if cols is not None else None
    else:
        pts_fit = pts
        cols_fit = cols

    Nf = pts_fit.shape[0]
    if Nf < min_cluster_pts:
        K = 1
    else:
        K = int(np.clip(round(Nf / max(pts_per_gaussian, 1)), k_min, k_max))
        K = max(1, min(K, Nf // max(min_cluster_pts, 1)))

    def _sample_or_empty(X, C, mu, k_seed):
        if int(samples_per_gaussian) <= 0:
            return []
        return _robust_sample_rgb_points_for_cluster(
            X=X,
            C=C,
            mu=mu,
            M=int(samples_per_gaussian),
            surface_quantile=surface_quantile,
            seed=k_seed,
            nn_min=nn_min,
            nn_radius=nn_radius,
            store_rgb_uint8=store_rgb_uint8,
        )

    if K == 1:
        mu = pts_fit.mean(axis=0)
        Xm = pts_fit - mu
        Sigma = (Xm.T @ Xm) / max(len(pts_fit) - 1, 1)
        Sigma = Sigma + np.eye(3) * reg_covar
        rgb = cols_fit.mean(axis=0) if cols_fit is not None else np.array([1.0, 1.0, 1.0])
        return (
            [
                {
                    "mu": mu.tolist(),
                    "Sigma": Sigma.tolist(),
                    "rgb": rgb.tolist(),
                    "w": 1.0,
                    "alpha": 1.0,
                    "samples": _sample_or_empty(pts_fit, cols_fit, mu, seed),
                }
            ],
            Nf,
        )

    # 2) clustering / fitting
    use_gmm_eff = bool(use_gmm) and _HAS_GMM
    gmm_means: Optional[np.ndarray] = None
    gmm_covs: Optional[np.ndarray] = None
    gmm_weights: Optional[np.ndarray] = None
    if use_gmm_eff:
        try:
            gmm = GaussianMixture(
                n_components=K,
                covariance_type="full",
                reg_covar=max(reg_covar, 1e-6),
                max_iter=int(gmm_max_iter),
                n_init=1,
                init_params="kmeans",
                random_state=seed,
            )
            gmm.fit(pts_fit)
            gmm_means = np.asarray(gmm.means_, dtype=np.float64)
            gmm_covs = np.asarray(gmm.covariances_, dtype=np.float64)
            gmm_weights = np.asarray(gmm.weights_, dtype=np.float64)
            labels = gmm.predict(pts_fit)
        except Exception as _e:
            logger.warning("[obj_repr] GMM fit failed (%s) → fallback to k-means", _e)
            use_gmm_eff = False
    if not use_gmm_eff:
        if _USE_SKLEARN:
            labels = KMeans(n_clusters=K, n_init="auto", random_state=seed).fit_predict(pts_fit)
        else:
            labels = _torch_kmeans(pts_fit, K=K, iters=30, seed=seed)

    gaussians: List[Dict[str, Any]] = []
    for k in range(K):
        idx_k = np.where(labels == k)[0]
        if idx_k.size < min_cluster_pts:
            continue
        Xk = pts_fit[idx_k]
        if use_gmm_eff and gmm_means is not None:
            mu = gmm_means[k]
            Sigma = gmm_covs[k] + np.eye(3) * reg_covar
            w = float(gmm_weights[k])
        else:
            mu = Xk.mean(axis=0)
            Xm = Xk - mu
            Sigma = (Xm.T @ Xm) / max(len(Xk) - 1, 1)
            Sigma = Sigma + np.eye(3) * reg_covar
            w = float(idx_k.size / Nf)
        Ck = cols_fit[idx_k] if cols_fit is not None else None
        rgb = Ck.mean(axis=0) if Ck is not None else np.array([1.0, 1.0, 1.0])
        gaussians.append(
            {
                "mu": mu.tolist() if hasattr(mu, "tolist") else list(mu),
                "Sigma": Sigma.tolist(),
                "rgb": rgb.tolist(),
                "w": w,
                "alpha": 1.0,
                "samples": _sample_or_empty(Xk, Ck, mu, seed + 7919 * k),
            }
        )

    if len(gaussians) == 0:
        mu = pts_fit.mean(axis=0)
        Xm = pts_fit - mu
        Sigma = (Xm.T @ Xm) / max(len(pts_fit) - 1, 1)
        Sigma = Sigma + np.eye(3) * reg_covar
        rgb = cols_fit.mean(axis=0) if cols_fit is not None else np.array([1.0, 1.0, 1.0])
        gaussians = [
            {
                "mu": mu.tolist(),
                "Sigma": Sigma.tolist(),
                "rgb": rgb.tolist(),
                "w": 1.0,
                "alpha": 1.0,
                "samples": _sample_or_empty(pts_fit, cols_fit, mu, seed),
            }
        ]

    return gaussians, Nf


# ─────────────────────────────────────────────────────────────────────────────
# Top-level dispatcher
# ─────────────────────────────────────────────────────────────────────────────
def compute_object_representations(
    objects: List[Dict[str, Any]],
    mode: str = "gmm",
    *,
    voxel_size: float = 0.015,
    max_points_fit: int = 8000,
    k_min: int = 4,
    k_max: int = 32,
    pts_per_gaussian: int = 150,
    min_cluster_pts: int = 12,
    reg_covar: float = 1e-6,
    samples_per_gaussian: int = 32,
    surface_quantile: float = 0.7,
    nn_min: int = 5,
    nn_radius: float = 0.03,
    store_rgb_uint8: bool = True,
    skip_bg_class_names: Tuple[str, ...] = ("wall", "floor", "ceiling"),
    seed: int = 0,
    gmm_max_iter: int = 80,
) -> Dict[str, Any]:
    """``objects`` 각 원소에 ``obj["gaussians"]`` / ``obj["gaussian_meta"]`` 를 in-place 주입.

    mode='k_ellipsoid' 면 ``samples_per_gaussian`` 를 강제로 0 으로 만들어 samples 저장만 끈다.
    """
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported repr mode: {mode}. choose from {SUPPORTED_MODES}")

    # samples: k_ellipsoid 만 강제로 끔 (메모리 절약). k_gaussian / gmm 은 사용자 값 사용.
    effective_samples = 0 if mode == "k_ellipsoid" else int(samples_per_gaussian)
    use_gmm = (mode == "gmm")
    if use_gmm and not _HAS_GMM:
        logger.warning("[obj_repr] mode=gmm requested but sklearn.mixture 없음 → k-means fallback")
        use_gmm = False
    bg_set = {str(c).strip().lower() for c in (skip_bg_class_names or ())}

    n_total = len(objects)
    n_skip_bg = 0
    n_skip_empty = 0
    n_built = 0
    total_gauss = 0

    for obj_index, obj in enumerate(objects):
        if obj is None:
            n_skip_empty += 1
            continue
        if obj.get("num_detections", 1) < 1:
            n_skip_empty += 1
            continue
        if obj.get("is_background", False):
            n_skip_bg += 1
            continue
        cls = str(obj.get("class_name", "unknown")).strip().lower()
        if bg_set and cls in bg_set:
            n_skip_bg += 1
            continue
        pcd = obj.get("pcd", None)
        if pcd is None or len(pcd.points) == 0:
            n_skip_empty += 1
            continue

        gaussians, used_n = _compute_gaussians_from_pcd(
            pcd,
            voxel_size=voxel_size,
            max_points_fit=max_points_fit,
            k_min=k_min,
            k_max=k_max,
            pts_per_gaussian=pts_per_gaussian,
            min_cluster_pts=min_cluster_pts,
            reg_covar=reg_covar,
            seed=seed,
            samples_per_gaussian=effective_samples,
            surface_quantile=surface_quantile,
            nn_min=nn_min,
            nn_radius=nn_radius,
            store_rgb_uint8=store_rgb_uint8,
            use_gmm=use_gmm,
            gmm_max_iter=gmm_max_iter,
        )

        cls_name = str(obj.get("class_name", "unknown"))
        for g_i, g in enumerate(gaussians):
            g["object_index"] = int(obj_index)
            g["class_name"] = cls_name
            g["gaussian_index"] = int(g_i)

        obj["gaussians"] = gaussians
        obj["gaussian_meta"] = {
            "mode": mode,
            "used_points": int(used_n),
            "voxel_size": float(voxel_size),
            "k_min": int(k_min),
            "k_max": int(k_max),
            "pts_per_gaussian": int(pts_per_gaussian),
            "samples_per_gaussian": int(effective_samples),
            "surface_quantile": float(surface_quantile),
            "nn_min": int(nn_min),
            "nn_radius": float(nn_radius),
            "rgb_uint8": bool(store_rgb_uint8),
            "num_gaussians": int(len(gaussians)),
        }
        n_built += 1
        total_gauss += len(gaussians)

    stats = {
        "mode": mode,
        "num_objects_total": n_total,
        "num_objects_built": n_built,
        "num_objects_skipped_bg": n_skip_bg,
        "num_objects_skipped_empty": n_skip_empty,
        "num_gaussians_total": total_gauss,
    }
    logger.info(
        "[obj_repr] mode=%s built=%d/%d (bg=%d, empty=%d) | gaussians=%d",
        mode,
        n_built,
        n_total,
        n_skip_bg,
        n_skip_empty,
        total_gauss,
    )
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Export (3DGS-like PLY + samples PLY + meta JSON)
# ─────────────────────────────────────────────────────────────────────────────
def _sigma_to_rot_scale(Sigma: np.ndarray, eps: float = 1e-6):
    """Sigma(3x3) → (R(3x3), scale(3))  with scale = sqrt(eigvals)."""
    S = 0.5 * (Sigma + Sigma.T) + np.eye(3) * eps
    evals, evecs = np.linalg.eigh(S)
    evals = np.maximum(evals, eps)
    if np.linalg.det(evecs) < 0:
        evecs[:, 2] *= -1
    return evecs, np.sqrt(evals)


def _rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        qw = 0.25 * S
        qx = (m21 - m12) / S
        qy = (m02 - m20) / S
        qz = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = np.sqrt(1.0 + m00 - m11 - m22) * 2
        qw = (m21 - m12) / S
        qx = 0.25 * S
        qy = (m01 + m10) / S
        qz = (m02 + m20) / S
    elif m11 > m22:
        S = np.sqrt(1.0 + m11 - m00 - m22) * 2
        qw = (m02 - m20) / S
        qx = (m01 + m10) / S
        qy = 0.25 * S
        qz = (m12 + m21) / S
    else:
        S = np.sqrt(1.0 + m22 - m00 - m11) * 2
        qw = (m10 - m01) / S
        qx = (m02 + m20) / S
        qy = (m12 + m21) / S
        qz = 0.25 * S
    return np.array([qx, qy, qz, qw], dtype=np.float32)


def export_object_representations(
    objects: List[Dict[str, Any]],
    out_prefix: str,
    *,
    scale_multiplier: float = 1.0,
    opacity_default: float = 1.0,
    write_samples_ply: Optional[bool] = None,
) -> Dict[str, str]:
    """obj["gaussians"] 가 채워진 상태에서 3DGS-like PLY + samples PLY + meta JSON 저장.

    ``out_prefix``: 확장자 없는 prefix. 예) ``.../room0_object_repr``
    => 저장:
      - ``{prefix}.ply``           3DGS-like gaussians
      - ``{prefix}_samples.ply``   per-gaussian RGB samples (samples 있을 때만)
      - ``{prefix}_meta.json``     per-gaussian metadata (no samples)
    """
    out_prefix_p = Path(out_prefix)
    out_prefix_p.parent.mkdir(parents=True, exist_ok=True)
    gauss_ply_path = str(out_prefix_p) + ".ply"
    samples_ply_path = str(out_prefix_p) + "_samples.ply"
    meta_json_path = str(out_prefix_p) + "_meta.json"

    rows: List[List[float]] = []
    meta: List[Dict[str, Any]] = []
    sample_pts: List[np.ndarray] = []
    sample_cols: List[np.ndarray] = []

    for obj_index, obj in enumerate(objects):
        if obj is None:
            continue
        if obj.get("num_detections", 1) < 1:
            continue
        if obj.get("is_background", False):
            continue
        gaussians = obj.get("gaussians", None)
        if not gaussians:
            continue

        for g in gaussians:
            mu = np.asarray(g["mu"], dtype=np.float32)
            Sigma = np.asarray(g["Sigma"], dtype=np.float32)
            R, scale = _sigma_to_rot_scale(Sigma)
            scale = scale * float(scale_multiplier)
            quat = _rotmat_to_quat_xyzw(R)
            rgb01 = np.clip(np.asarray(g.get("rgb", [1, 1, 1]), dtype=np.float32), 0.0, 1.0)
            opacity = float(g.get("alpha", opacity_default))
            rows.append(
                [
                    mu[0], mu[1], mu[2],
                    0.0, 0.0, 0.0,
                    rgb01[0], rgb01[1], rgb01[2],
                    opacity,
                    scale[0], scale[1], scale[2],
                    quat[0], quat[1], quat[2], quat[3],
                ]
            )
            meta.append(
                {
                    "object_index": int(g.get("object_index", obj_index)),
                    "class_name": str(g.get("class_name", obj.get("class_name", "unknown"))),
                    "gaussian_index": int(g.get("gaussian_index", -1)),
                    "w": float(g.get("w", 1.0)),
                    "alpha": float(g.get("alpha", opacity_default)),
                    "mu": mu.tolist(),
                    "Sigma": Sigma.tolist(),
                    "rgb": rgb01.tolist(),
                }
            )

            samples = g.get("samples", None)
            if samples:
                xyz = np.asarray([s["xyz"] for s in samples], dtype=np.float32)
                rgb = np.asarray([s["rgb"] for s in samples])
                if rgb.dtype != np.uint8:
                    rgb = rgb.astype(np.float32)
                    if np.nanmax(rgb) <= 1.5:
                        rgb = rgb * 255.0
                    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
                sample_pts.append(xyz)
                sample_cols.append(rgb)

    if len(rows) == 0:
        logger.warning("[obj_repr] no gaussians to export (rows=0)")
        return {}

    rows_arr = np.asarray(rows, dtype=np.float32)
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            f"element vertex {rows_arr.shape[0]}",
            "property float x",
            "property float y",
            "property float z",
            "property float nx",
            "property float ny",
            "property float nz",
            "property float f_dc_0",
            "property float f_dc_1",
            "property float f_dc_2",
            "property float opacity",
            "property float scale_0",
            "property float scale_1",
            "property float scale_2",
            "property float rot_0",
            "property float rot_1",
            "property float rot_2",
            "property float rot_3",
            "end_header",
        ]
    )
    with open(gauss_ply_path, "w") as f:
        f.write(header + "\n")
        for r in rows_arr:
            f.write(" ".join(f"{x:.6f}" for x in r.tolist()) + "\n")

    samples_written = False
    do_samples = write_samples_ply if write_samples_ply is not None else (len(sample_pts) > 0)
    if do_samples and len(sample_pts) > 0:
        P = np.concatenate(sample_pts, axis=0).astype(np.float32)
        C = np.concatenate(sample_cols, axis=0).astype(np.uint8)
        header_s = "\n".join(
            [
                "ply",
                "format ascii 1.0",
                f"element vertex {P.shape[0]}",
                "property float x",
                "property float y",
                "property float z",
                "property uchar red",
                "property uchar green",
                "property uchar blue",
                "end_header",
            ]
        )
        with open(samples_ply_path, "w") as f:
            f.write(header_s + "\n")
            for i in range(P.shape[0]):
                x, y, z = P[i].tolist()
                r, g, b = C[i].tolist()
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
        samples_written = True

    with open(meta_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_gaussians": int(rows_arr.shape[0]),
                "has_samples": bool(samples_written),
                "gaussians": meta,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(
        "[obj_repr] exported %d gaussians → %s (samples=%s)",
        rows_arr.shape[0],
        gauss_ply_path,
        "on" if samples_written else "off",
    )
    return {
        "ply": gauss_ply_path,
        "samples_ply": samples_ply_path if samples_written else "",
        "meta_json": meta_json_path,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GLB export (object-colored K-Gaussian ellipsoids)
# ─────────────────────────────────────────────────────────────────────────────
def _get_opengl_matrix() -> np.ndarray:
    """mapping.export._get_opengl_matrix 와 동일한 OpenGL 변환."""
    return np.array(
        [
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )


def _compute_init_T(gt_extrinsic: np.ndarray) -> np.ndarray:
    """``export_object_glb`` 와 동일 규약의 world→GLB 변환 (첫 프레임 기준)."""
    if Rotation is None:
        raise RuntimeError("scipy.spatial.transform.Rotation 필요 (trimesh와 함께 설치)")
    num_cams = len(gt_extrinsic)
    ext4x4 = np.zeros((num_cams, 4, 4), dtype=np.float64)
    ext4x4[:, :3, :4] = gt_extrinsic
    ext4x4[:, 3, 3] = 1
    align_rot = np.eye(4)
    align_rot[:3, :3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    return np.linalg.inv(ext4x4[0]) @ _get_opengl_matrix() @ align_rot


def export_object_repr_glb(
    objects: List[Dict[str, Any]],
    gt_extrinsic: Optional[np.ndarray],
    save_path: str,
    *,
    n_sigma: float = 1.5,
    subdivisions: int = 2,
    min_scale: float = 1e-3,
    max_gaussians: Optional[int] = None,
    use_gaussian_rgb: bool = False,
) -> Optional[str]:
    """객체별 K-Gaussian 들을 ellipsoid 메시로 합쳐 GLB 저장.

    각 Gaussian:
      - unit icosphere → 비등방 scale = n_sigma * sqrt(eig(Sigma)) → R · translate(mu)
      - 색상은 객체별 ``obj["inst_color"]`` (0~1 float, RGB)  ─ 객체마다 다르게
        (``use_gaussian_rgb=True`` 이면 각 가우시안의 평균 rgb 사용)

    좌표계는 ``export_object_glb`` 와 동일 (gt_extrinsic 첫 프레임 기준 init_T 적용).
    """
    if not _HAS_TRIMESH:
        logger.warning("[obj_repr] trimesh 미설치 → GLB export skip")
        return None

    init_T = _compute_init_T(gt_extrinsic) if gt_extrinsic is not None else np.eye(4)

    # 공유 unit sphere (subdivisions=1: 20 faces, 12 verts → 가벼움)
    base_sphere = trimesh.creation.icosphere(subdivisions=int(subdivisions), radius=1.0)
    base_v = np.asarray(base_sphere.vertices, dtype=np.float64)  # (V,3)
    base_f = np.asarray(base_sphere.faces, dtype=np.int64)       # (F,3)
    V = base_v.shape[0]
    F = base_f.shape[0]

    all_v: List[np.ndarray] = []
    all_f: List[np.ndarray] = []
    all_c: List[np.ndarray] = []  # per-vertex RGBA uint8
    vert_offset = 0
    n_gauss_total = 0

    for obj_index, obj in enumerate(objects):
        if obj is None:
            continue
        if obj.get("num_detections", 1) < 1:
            continue
        if obj.get("is_background", False):
            continue
        gaussians = obj.get("gaussians", None)
        if not gaussians:
            continue

        inst_color = np.asarray(obj.get("inst_color", [1.0, 1.0, 1.0]), dtype=np.float64)
        inst_color = np.clip(inst_color, 0.0, 1.0)
        inst_rgba_u8 = np.concatenate(
            [(inst_color * 255.0).astype(np.uint8), np.array([255], dtype=np.uint8)]
        )

        for g in gaussians:
            if max_gaussians is not None and n_gauss_total >= int(max_gaussians):
                break

            mu = np.asarray(g["mu"], dtype=np.float64)
            Sigma = np.asarray(g["Sigma"], dtype=np.float64)
            R, scale = _sigma_to_rot_scale(Sigma)
            scale = np.maximum(scale * float(n_sigma), float(min_scale))

            # 변환: world_pt = R · diag(scale) · base_v + mu
            v_local = base_v * scale[None, :]            # (V,3) scale
            v_world = v_local @ R.T + mu[None, :]        # rotate + translate
            v_world_h = np.concatenate(
                [v_world, np.ones((V, 1), dtype=np.float64)], axis=1
            )
            v_init = (init_T @ v_world_h.T).T[:, :3].astype(np.float32)

            color = inst_rgba_u8
            if use_gaussian_rgb:
                grgb = np.clip(np.asarray(g.get("rgb", inst_color), dtype=np.float64), 0.0, 1.0)
                color = np.concatenate(
                    [(grgb * 255.0).astype(np.uint8), np.array([255], dtype=np.uint8)]
                )

            all_v.append(v_init)
            all_f.append(base_f + vert_offset)
            all_c.append(np.tile(color, (V, 1)))
            vert_offset += V
            n_gauss_total += 1

        if max_gaussians is not None and n_gauss_total >= int(max_gaussians):
            break

    if n_gauss_total == 0:
        logger.warning("[obj_repr] no gaussians to export to GLB")
        return None

    verts = np.concatenate(all_v, axis=0).astype(np.float32)
    faces = np.concatenate(all_f, axis=0).astype(np.int64)
    colors = np.concatenate(all_c, axis=0).astype(np.uint8)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=colors, process=False)

    scene = trimesh.Scene()
    scene.add_geometry(mesh)

    save_path_p = Path(save_path)
    save_path_p.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(save_path_p))
    logger.info(
        "[obj_repr] exported %d gaussian ellipsoids (n_sigma=%.2f) → %s",
        n_gauss_total,
        float(n_sigma),
        str(save_path_p),
    )
    return str(save_path_p)
