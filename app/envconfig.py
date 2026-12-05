"""Environment overrides for the frozen settings dataclasses.

Defaults stay on the dataclass; an env var only replaces a field when it is set
to something other than the empty string.
"""

import os
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple


class EnvOverride(NamedTuple):
    env_var: str
    parse: Callable[[str], Any]


def read_overrides(overrides: Mapping[str, EnvOverride]) -> dict[str, Any]:
    """Field name -> parsed value for every override the environment provides."""
    return {
        field_name: override.parse(raw_value)
        for field_name, override in overrides.items()
        if (raw_value := os.getenv(override.env_var)) not in (None, "")
    }
