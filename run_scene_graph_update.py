#!/usr/bin/env python3
"""Scene Update v1 — CLI entry.

Usage example
-------------
    python run_scene_graph_update.py \
        --before_scene_dir /path/to/initial_results/<scene> \
        --new_target_dir   /path/to/data/FloorPlan \
        --save_dir         /path/to/scene_update_results/<scene>

Defaults:
- ``--new_target_dir`` 안에서 ``next_results/`` + ``next_traj.txt`` 를 찾는다
- ``cam_params.json`` 은 new_target_dir 의 부모/조부모 디렉터리에서 자동 검색
  (필요 시 ``--cam_params_path`` 로 명시)
- ``--save_dir`` 미지정시 ``<before_scene_dir>/../scene_update_results/<scene>``

이 스크립트는 ``run_initial_scene_graph.py`` 와 별개. 기존
파이프라인에 영향 0.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

# Ensure SGGT root is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_update.config import SUConfig
from scene_update.runner import run_scene_update


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> None:
    p = argparse.ArgumentParser(description="SGGT Scene Update v1 (IGGT-based change detection)")
    p.add_argument("--before_scene_dir", type=str, required=True,
                   help="initial run 의 산출물 디렉터리 (nodes.json, *_clip_features.npy, "
                        "*_object_repr_meta.json, RGB_D_for_next/ 가 들어 있어야 함)")
    p.add_argument("--new_target_dir", type=str, required=True,
                   help="새 시퀀스 위치. 그 안에 next_results/ + next_traj.txt")
    p.add_argument("--save_dir", type=str, default=None,
                   help="결과 저장 디렉터리 (생략 시 before_scene_dir 옆에 자동 생성)")
    p.add_argument("--cam_params_path", type=str, default=None,
                   help="cam_params.json 경로 (미지정 시 new_target_dir 부근에서 자동 검색)")
    p.add_argument("--scene_name", type=str, default="",
                   help="scene 이름 (미지정 시 before_scene_dir basename)")
    p.add_argument("--log_level", type=str, default="INFO")
    # ── scene-update 전용 노브 (base v7_8 와 무관한 새 임계값들만) ──
    p.add_argument("--tau_iggt_sim", type=float, default=None,
                   help="IGGT cosine 게이팅 임계값 (default 0.30)")
    p.add_argument("--tau_match_gaussian_dist", type=float, default=None,
                   help="K-Gauss μ 매칭 거리 한계 m (default 0.25)")
    p.add_argument("--tau_new_gaussian_dist", type=float, default=None,
                   help="created 판정 거리 m (default 0.25)")
    p.add_argument("--min_consecutive_frames", type=int, default=None,
                   help="created 확정 최소 연속 frame (default 5)")
    p.add_argument("--min_total_detections", type=int, default=None,
                   help="created 확정 최소 누적 검출 (default 10)")
    p.add_argument("--max_alive_per_det", type=int, default=None,
                   help="new mask 하나가 alive 처리할 before object 최대 개수 (default 1)")

    # ── viz ──
    p.add_argument("--no_glb", action="store_true", help="GLB 시각화 비활성")
    p.add_argument("--alive_glb_context", action="store_true",
                   help="combined GLB 에 alive 객체 회색 컨텍스트 추가")
    args = p.parse_args()

    _setup_logging(args.log_level)

    su_cfg = SUConfig(
        before_scene_dir=args.before_scene_dir,
        new_target_dir=args.new_target_dir,
        save_dir=args.save_dir or "",
        scene_name=args.scene_name or "",
        log_level=args.log_level,
    )
    # cam_params_path 는 명시됐을 때만 — 안 그러면 default_factory (AI2THOR) 유지
    if args.cam_params_path:
        su_cfg.cam_params_path = args.cam_params_path

    # CLI overrides — scene-update 전용 노브만 (base v7_8 값은 코드 안에서 자동 참조)
    if args.tau_iggt_sim is not None:
        su_cfg.tau_iggt_sim = float(args.tau_iggt_sim)
    if args.tau_match_gaussian_dist is not None:
        su_cfg.tau_match_gaussian_dist = float(args.tau_match_gaussian_dist)
    if args.tau_new_gaussian_dist is not None:
        su_cfg.tau_new_gaussian_dist = float(args.tau_new_gaussian_dist)
    if args.min_consecutive_frames is not None:
        su_cfg.min_consecutive_frames = int(args.min_consecutive_frames)
    if args.min_total_detections is not None:
        su_cfg.min_total_detections = int(args.min_total_detections)
    if args.max_alive_per_det is not None:
        su_cfg.max_alive_per_det = int(args.max_alive_per_det)
    if args.no_glb:
        su_cfg.viz_glb_enabled = False
    if args.alive_glb_context:
        su_cfg.viz_glb_with_alive_context = True

    result = run_scene_update(su_cfg)
    print()
    print("=" * 60)
    print(f"Scene update done — save_dir: {result['save_dir']}")
    print(f"  num_before       = {result['num_before']}")
    print(f"  num_alive        = {result['num_alive']}")
    print(f"  num_disappeared  = {result['num_disappeared']}")
    print(f"  num_appeared     = {result['num_appeared']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
