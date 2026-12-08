"""Anchor frame 선정 — greedy set-cover.

scene_update 의 모든 chunk forward 에서 같이 통과시킬 anchor 후보들을 한 번에
정한다. 정책: ``RGB_D_for_next/`` 의 frame 중에서 **아직 안 커버된 객체를 가장 많이
새로 커버하는** frame 을 반복 선택. 모든 객체가 커버되면 종료. (기본)

옵션:
- ``max_anchors``: 절대 최대 (None = 모든 객체 커버될 때까지)
- ``include_bg``: bg 객체도 커버 대상에 포함할지 (기본 False — anchor 의 IGGT 효율 ↑)

사용자 결정사항대로 ``M = len(RGB_D_for_next 전체)`` 가 default 지만, set-cover 가
모든 객체를 일찍 커버하면 더 작게 끝날 수 있다. cap 으로 max_anchors 줄 수 있음.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set, Tuple

from .before_loader import AnchorFrameRecord, BeforeObject

logger = logging.getLogger(__name__)


def select_anchors_greedy(
    anchor_records: List[AnchorFrameRecord],
    before_objects: List[BeforeObject],
    *,
    max_anchors: Optional[int] = None,
    include_bg: bool = False,
    min_objects_to_cover: int = 1,
) -> List[AnchorFrameRecord]:
    """Greedy set-cover anchor 선정.

    Parameters
    ----------
    anchor_records : RGB_D_for_next 의 모든 frame 후보
    before_objects : initial scene 의 객체들
    max_anchors    : 최대 anchor 개수. None 이면 모두 커버될 때까지.
    include_bg     : bg 객체도 커버 대상에 포함할지

    Returns
    -------
    선택된 AnchorFrameRecord 리스트 (원본 순서가 아니라 선택 순서).
    """
    if not anchor_records:
        logger.warning("[anchor_selector] no anchor candidates")
        return []

    # 커버 대상 객체 집합 (canonical index)
    cover_targets: Set[int] = set()
    for o in before_objects:
        if (not include_bg) and o.is_background:
            continue
        if o.num_detections < min_objects_to_cover:
            continue
        cover_targets.add(int(o.index))

    if not cover_targets:
        logger.warning("[anchor_selector] no objects to cover (all bg or empty)")
        return list(anchor_records)  # 그냥 전부 반환

    # frame_id → set of object_indices visible
    frame_to_objs: Dict[int, Set[int]] = {}
    for rec in anchor_records:
        objs = {int(x) for x in rec.object_indices if int(x) in cover_targets}
        if objs:
            frame_to_objs[rec.sample_idx] = objs

    if not frame_to_objs:
        logger.warning("[anchor_selector] no frame contains any cover target")
        return list(anchor_records)

    # quick lookup: sample_idx → record
    rec_by_idx: Dict[int, AnchorFrameRecord] = {r.sample_idx: r for r in anchor_records}

    remaining = set(cover_targets)
    chosen_records: List[AnchorFrameRecord] = []
    chosen_idxs: Set[int] = set()

    cap = max_anchors if max_anchors is not None else len(frame_to_objs)
    while remaining and len(chosen_records) < cap:
        # 남은 객체를 가장 많이 새로 커버하는 frame 선택
        best_idx: Optional[int] = None
        best_gain = 0
        for fi, objs in frame_to_objs.items():
            if fi in chosen_idxs:
                continue
            gain = len(objs & remaining)
            if gain > best_gain:
                best_gain = gain
                best_idx = fi
        if best_idx is None or best_gain == 0:
            break
        chosen_records.append(rec_by_idx[best_idx])
        chosen_idxs.add(best_idx)
        remaining -= frame_to_objs[best_idx]

    n_cov = len(cover_targets - remaining)
    logger.info(
        f"[anchor_selector] selected {len(chosen_records)} anchor frames | "
        f"covered {n_cov}/{len(cover_targets)} non-bg objects "
        f"(uncovered={sorted(remaining)[:10]}{'...' if len(remaining) > 10 else ''})"
    )

    return chosen_records


def select_anchors_all(
    anchor_records: List[AnchorFrameRecord],
) -> List[AnchorFrameRecord]:
    """RGB_D_for_next 전체를 anchor 로 사용 (사용자 결정 #3 의 기본)."""
    return list(anchor_records)


def select_anchors(
    anchor_records: List[AnchorFrameRecord],
    before_objects: List[BeforeObject],
    *,
    strategy: str = "all",
    max_anchors: Optional[int] = None,
    include_bg: bool = False,
) -> List[AnchorFrameRecord]:
    """Strategy dispatcher.

    - ``"all"``    : RGB_D_for_next 전체 (default — 결정사항 #3)
    - ``"greedy"`` : greedy set-cover (max_anchors 로 cap 가능)
    """
    if strategy == "all":
        return select_anchors_all(anchor_records)
    if strategy == "greedy":
        return select_anchors_greedy(
            anchor_records,
            before_objects,
            max_anchors=max_anchors,
            include_bg=include_bg,
        )
    raise ValueError(f"unknown anchor strategy: {strategy}")
