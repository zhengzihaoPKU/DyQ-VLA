"""Human-facing names kept separate from numerical precision plans."""

from __future__ import annotations

import re


PLAN_ALIASES = {"low": (4, 4), "high": (8, 4)}
PLAN_PATTERN = re.compile(r"^P(2|4|8|16)F(2|4|8|16)$")
RUN_LABEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def parse_plans(value: str) -> tuple[tuple[int, int], ...]:
    parsed = []
    for item in value.split(","):
        normalized = item.strip()
        if normalized.lower() in PLAN_ALIASES:
            parsed.append(PLAN_ALIASES[normalized.lower()])
            continue
        match = PLAN_PATTERN.match(normalized.upper())
        if match is None:
            raise ValueError(f"Invalid precision plan {item!r}; use low or high")
        parsed.append((int(match.group(1)), int(match.group(2))))
    if not parsed:
        raise ValueError("At least one precision plan is required")
    return tuple(parsed)


def validate_run_label(value: str) -> str:
    if RUN_LABEL_PATTERN.fullmatch(value) is None:
        raise ValueError("run label must be 1–64 letters, digits, underscores or hyphens")
    return value


def schedule_name(plans: tuple[tuple[int, int], ...]) -> str:
    return "_".join(f"P{prefix}F{flow}" for prefix, flow in plans)


def selector_name(
    plans: tuple[tuple[int, int], ...], selector: str, run_label: str | None = None
) -> str:
    if run_label is not None:
        return validate_run_label(run_label)
    if selector == "fixed":
        return schedule_name(plans)
    return f"{selector}_" + schedule_name(plans)
