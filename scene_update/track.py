"""Consec-frame tracking — concept-graphs 의 ``_cd_track_*`` 그대로 포팅.

각 created 객체에 다음 필드 부여:
  - ``_cd_track_id``  : uuid
  - ``_cd_last_frame``: 마지막 hit frame_idx
  - ``_cd_curr_run``  : 현재 연속 hit 길이
  - ``_cd_max_run``   : 시퀀스 통틀어 최대 연속 hit 길이
  - ``_cd_frames``    : 이 객체가 hit 된 모든 frame_idx 리스트
  - ``_cd_obs_indices``: 이 객체가 hit 된 처리 순서 리스트. keyframe-only
                         update 에서는 raw frame_idx 대신 이 순서로 consec 판단.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List


def _run_values(obj: Dict[str, Any]) -> List[int]:
    """Consec 판단에 쓸 sequence 값. keyframe order가 있으면 우선 사용."""
    obs = obj.get("_cd_obs_indices", None)
    if isinstance(obs, list) and obs:
        return [int(x) for x in obs]
    return [int(x) for x in (obj.get("_cd_frames", []) or [])]


def _max_consecutive(values: List[int], max_gap: int = 1) -> int:
    if not isinstance(values, list) or len(values) == 0:
        return 0
    vals = sorted({int(x) for x in values})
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


def cd_track_init(obj: Dict[str, Any], frame_idx: int, obs_idx: int | None = None) -> None:
    fi = int(frame_idx)
    oi = int(obs_idx) if obs_idx is not None else fi
    if "_cd_track_id" not in obj:
        obj["_cd_track_id"] = uuid.uuid4().hex
    obj["_cd_last_frame"] = fi
    obj["_cd_last_obs"] = oi
    obj["_cd_curr_run"] = 1
    obj["_cd_max_run"] = 1
    obj["_cd_frames"] = [fi]
    obj["_cd_obs_indices"] = [oi]


def cd_track_hit(obj: Dict[str, Any], frame_idx: int, obs_idx: int | None = None) -> None:
    """이 객체가 frame_idx 에 (다시) 관측됐음을 기록 — 같은 frame 에서 중복 hit 방지."""
    fi = int(frame_idx)
    oi = int(obs_idx) if obs_idx is not None else fi
    last = obj.get("_cd_last_frame", None)
    if last is not None and int(last) == fi:
        return  # 같은 frame 이면 1회만

    last_obs = obj.get("_cd_last_obs", None)
    if last_obs is not None and int(last_obs) == oi - 1:
        curr = int(obj.get("_cd_curr_run", 1)) + 1
    else:
        curr = 1

    obj["_cd_curr_run"] = curr
    obj["_cd_max_run"] = max(int(obj.get("_cd_max_run", 1)), curr)
    obj["_cd_last_frame"] = fi
    obj["_cd_last_obs"] = oi
    frames = obj.get("_cd_frames", None)
    if not isinstance(frames, list):
        frames = []
        obj["_cd_frames"] = frames
    frames.append(fi)
    obs = obj.get("_cd_obs_indices", None)
    if not isinstance(obs, list):
        obs = []
        obj["_cd_obs_indices"] = obs
    obs.append(oi)


def merge_tracks(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    """객체 병합 시 두 track 정보 합치기 (frames union → max_run 재계산)."""
    a = list(dst.get("_cd_frames", []) or [])
    b = list(src.get("_cd_frames", []) or [])
    merged = sorted(set(int(x) for x in (a + b)))
    dst["_cd_frames"] = merged
    if not merged:
        dst["_cd_max_run"] = 0
        dst["_cd_curr_run"] = 0
        return
    obs_a = list(dst.get("_cd_obs_indices", []) or [])
    obs_b = list(src.get("_cd_obs_indices", []) or [])
    obs_merged = sorted(set(int(x) for x in (obs_a + obs_b)))
    if obs_merged:
        dst["_cd_obs_indices"] = obs_merged
    best = _max_consecutive(obs_merged if obs_merged else merged)
    dst["_cd_max_run"] = int(best)
    dst["_cd_curr_run"] = int(best)
    dst["_cd_last_frame"] = int(merged[-1])
    if obs_merged:
        dst["_cd_last_obs"] = int(obs_merged[-1])
    if "_cd_track_id" not in dst:
        dst["_cd_track_id"] = src.get("_cd_track_id", uuid.uuid4().hex)


def max_consecutive_from_frames(frames: List[int], max_gap: int = 1) -> int:
    return _max_consecutive(frames, max_gap=max_gap)


def prune_by_consecutive(
    objs: List[Dict[str, Any]],
    *,
    min_consecutive_frames: int,
    min_total_detections: int,
    max_gap: int = 1,
) -> List[Dict[str, Any]]:
    """min_consec ∧ min_total 통과한 객체만 유지."""
    kept: List[Dict[str, Any]] = []
    for o in objs:
        max_run = _max_consecutive(_run_values(o), max_gap=max_gap)
        if max_run == 0:
            max_run = int(o.get("num_detections", 0) or 0)
        o["_cd_max_run_confirm"] = int(max_run)
        o["_cd_consecutive_max_gap"] = int(max_gap)

        total = o.get("num_detections", None)
        if total is None:
            fr = o.get("_cd_frames", [])
            total = len(fr) if isinstance(fr, list) else 0
        total = int(total)

        if int(max_run) >= int(min_consecutive_frames) and total >= int(min_total_detections):
            kept.append(o)
    return kept
