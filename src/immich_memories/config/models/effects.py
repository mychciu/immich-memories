"""Which effects a film may use: all of them, the special combinations, the heavy ones."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EffectsConfig(BaseModel):
    """The switches of the step that runs after a film's shots are chosen.

    `combinations` and `heavy` are not offered yet (`config.unsupported.UPCOMING`): no effect
    follows them so far.
    """

    enabled: bool = Field(
        default=True,
        description="Show walls and mosaics of pictures in a film. Off plays every shot on its own",
    )
    combinations: bool = Field(
        default=True,
        description="Effects that need a particular combination of pictures",
    )
    heavy: bool = Field(
        default=True,
        description="Effects that take much longer to draw",
    )
