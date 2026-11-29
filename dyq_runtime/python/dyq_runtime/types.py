from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class ActBits(IntEnum):
    A2 = 2
    A4 = 4
    A8 = 8
    A16 = 16

    @classmethod
    def parse(cls, value: int | "ActBits") -> "ActBits":
        try:
            return cls(int(value))
        except ValueError as exc:
            raise ValueError(
                f"activation bits must be one of 2, 4, 8, 16; got {value}"
            ) from exc


@dataclass(frozen=True, slots=True)
class PrecisionPlan:
    prefix_bits: ActBits
    flow_bits: ActBits

    def __post_init__(self) -> None:
        object.__setattr__(self, "prefix_bits", ActBits.parse(self.prefix_bits))
        object.__setattr__(self, "flow_bits", ActBits.parse(self.flow_bits))

    @property
    def graph_pair(self) -> tuple[str, str]:
        return (
            f"prefix_A{int(self.prefix_bits)}",
            f"flow_A{int(self.flow_bits)}",
        )
