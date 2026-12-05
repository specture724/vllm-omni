# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Explicit path/field parity exceptions with their umbrella gate references."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ComparisonException:
    """Allow one intentional field difference; reject missing rationale and blanket paths."""

    family: str
    tensor_pattern: str
    field: str
    reason: str
    gate_exception: str

    def __post_init__(self) -> None:
        """Require a scoped path, field, family, explanation, and gate reference."""
        if any(not value.strip() for value in vars(self).values()):
            raise ValueError("comparison exceptions require every field, including reason and gate_exception")
        if not self.tensor_pattern.strip("*?.[]"):
            raise ValueError("blanket comparison exceptions are forbidden")


EXCEPTIONS: tuple[ComparisonException, ...] = ()
