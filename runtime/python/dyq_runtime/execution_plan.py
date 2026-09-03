from __future__ import annotations

from dataclasses import asdict, dataclass

from .manifest import ModuleSpec, RuntimeManifest


@dataclass(frozen=True, slots=True)
class PackedLinearGroup:
    name: str
    kind: str
    members: tuple[str, ...]
    in_features: int
    output_splits: tuple[int, ...]
    stage: str
    channel_layout: str

    @property
    def out_features(self) -> int:
        return sum(self.output_splits)

    def payload(self) -> dict[str, object]:
        value = asdict(self)
        value["members"] = list(self.members)
        value["output_splits"] = list(self.output_splits)
        return value


def _candidate(
    by_name: dict[str, ModuleSpec],
    prefix: str,
    suffixes: tuple[str, ...],
    kind: str,
) -> PackedLinearGroup | None:
    names = tuple(prefix + suffix for suffix in suffixes)
    specs = [by_name.get(name) for name in names]
    if any(spec is None or not spec.quantized for spec in specs):
        return None
    concrete = [spec for spec in specs if spec is not None]
    if len({spec.in_features for spec in concrete}) != 1:
        raise ValueError(f"fusion members have inconsistent K: {names}")
    if len({spec.group for spec in concrete}) != 1:
        raise ValueError(f"fusion members cross runtime stages: {names}")
    return PackedLinearGroup(
        name=prefix + kind,
        kind=kind,
        members=names,
        in_features=concrete[0].in_features,
        output_splits=tuple(spec.out_features for spec in concrete),
        stage=concrete[0].group,
        channel_layout=(
            "gate_up_interleaved_v1" if kind == "gate_up_proj" else "concatenated"
        ),
    )


def build_packed_linear_groups(manifest: RuntimeManifest) -> tuple[PackedLinearGroup, ...]:
    """Create the unique W4 storage/GEMM groups without duplicating weights."""

    by_name = {module.name: module for module in manifest.modules}
    groups: list[PackedLinearGroup] = []
    consumed: set[str] = set()
    attention_prefixes = sorted(
        {module.name[: -len("q_proj")] for module in manifest.modules if module.name.endswith("q_proj")}
    )
    for prefix in attention_prefixes:
        group = _candidate(by_name, prefix, ("q_proj", "k_proj", "v_proj"), "qkv_proj")
        if group is not None:
            groups.append(group)
            consumed.update(group.members)
    mlp_prefixes = sorted(
        {module.name[: -len("gate_proj")] for module in manifest.modules if module.name.endswith("gate_proj")}
    )
    for prefix in mlp_prefixes:
        group = _candidate(by_name, prefix, ("gate_proj", "up_proj"), "gate_up_proj")
        if group is not None:
            groups.append(group)
            consumed.update(group.members)
    for spec in manifest.modules:
        if not spec.quantized or spec.name in consumed:
            continue
        groups.append(
            PackedLinearGroup(
                name=spec.name,
                kind="linear",
                members=(spec.name,),
                in_features=spec.in_features,
                output_splits=(spec.out_features,),
                stage=spec.group,
                channel_layout="concatenated",
            )
        )
        consumed.add(spec.name)
    expected = {module.name for module in manifest.modules if module.quantized}
    if consumed != expected:
        raise AssertionError(f"packed execution plan coverage mismatch: {sorted(expected - consumed)}")
    return tuple(sorted(groups, key=lambda group: group.name))
