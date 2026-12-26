"""The groups a cut's film shows, for the places that show the cut picture by picture."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from immich_memories.analysis.dynamic.saved import read_dynamic_plan
from immich_memories.analysis.dynamic.units import GROUP

__all__ = ["GroupInCut", "groups_in_cut"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GroupInCut:
    """One group: the shots of the cut it is built around, and the pictures only it shows."""

    shots: tuple[str, ...]
    extra: tuple[str, ...]


def groups_in_cut(attempt_dir: Path) -> tuple[GroupInCut, ...]:
    """The groups planned for this cut, none when it kept no plan or one that can't be read."""
    try:
        plan = read_dynamic_plan(attempt_dir)
    except (OSError, ValueError):
        logger.debug("The dynamic plan could not be read", exc_info=True)
        return ()
    if plan is None:
        return ()
    return tuple(GroupInCut(u.chosen, u.extra) for u in plan.units if u.kind == GROUP)
