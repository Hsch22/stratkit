"""Stratagem Pattern Adapters: zero-hardcoding support for all StratagemDSL patterns.

Built-in adapters match `stratagemdsl.semantics.patterns.library.PATTERNS`:
  - Lure           (调虎离山): C111–C113
  - Feint          (声东击西): C101–C103
  - IndirectRelief (围魏救赵): C121–C123
  - CovertBypass   (暗度陈仓): C131–C132
  - Trap           (关门捉贼): C141–C142

Also supports custom external adapters via JSON (stdlib) or YAML (if PyYAML installed).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stratkit.strat_parser import StratDoc, TransitionNode, expr_identifiers


@dataclass(frozen=True)
class PatternAdapter:
    name: str
    chinese_name: str
    obligations: tuple[str, ...]
    # Keys inside `intent { pattern <Name> { <key> = <entity>; ... } }`
    stimulus_actor_key: str | None      # e.g. bait / decoy / relief_force / covert_force / lure
    enemy_force_key: str | None         # e.g. enemy / defenders / pressure_force / blocker
    exploit_force_key: str | None       # e.g. strike_force / main_force / relief_force / covert_force / trap_force
    primary_target_key: str | None      # e.g. stronghold / real_target / pressure_force / target / objective
    decoy_target_key: str | None = None # e.g. fake_target / diversion_target / lure_zone
    protected_asset_key: str | None = None  # e.g. protected_target
    # Canonical causal-chain derive aliases: stimulus -> shift -> window
    stimulus_derives: tuple[str, ...] = ()
    shift_derives: tuple[str, ...] = ()
    window_derives: tuple[str, ...] = ()
    # Phase names representing premature-rush punishment (not unintended relocation shortcuts)
    punish_phases: tuple[str, ...] = ("caught", "punished", "intercepted")
    # Whether enemy relocation away from post is the central mechanism (controls λ computation)
    tracks_enemy_relocation: bool = True


BUILTIN_ADAPTERS: dict[str, PatternAdapter] = {
    "Lure": PatternAdapter(
        name="Lure",
        chinese_name="调虎离山",
        obligations=("C111", "C112", "C113"),
        stimulus_actor_key="bait",
        enemy_force_key="enemy",
        exploit_force_key="strike_force",
        primary_target_key="stronghold",
        decoy_target_key="lure_zone",
        stimulus_derives=("bait_shown", "lure_shown", "stimulus_shown"),
        shift_derives=("guard_relocated", "enemy_relocated", "defenders_pulled"),
        window_derives=("stronghold_exposed", "exposed"),
        tracks_enemy_relocation=True,
    ),
    "Feint": PatternAdapter(
        name="Feint",
        chinese_name="声东击西",
        obligations=("C101", "C102", "C103"),
        stimulus_actor_key="decoy",
        enemy_force_key="defenders",
        exploit_force_key="main_force",
        primary_target_key="real_target",
        decoy_target_key="fake_target",
        stimulus_derives=("feint_shown", "decoy_committed", "decoy_shown", "threat_shown"),
        shift_derives=("defenders_pulled", "defenders_relocated", "guard_relocated"),
        window_derives=("exposed", "real_exposed", "stronghold_exposed"),
        tracks_enemy_relocation=True,
    ),
    "IndirectRelief": PatternAdapter(
        name="IndirectRelief",
        chinese_name="围魏救赵",
        obligations=("C121", "C122", "C123"),
        stimulus_actor_key="relief_force",
        enemy_force_key="pressure_force",
        exploit_force_key="relief_force",
        primary_target_key="pressure_force",
        decoy_target_key="diversion_target",
        protected_asset_key="protected_target",
        stimulus_derives=("threat_shown", "diversion_active", "rear_threatened"),
        shift_derives=("pressure_redirected", "enemy_redirected", "guard_relocated"),
        window_derives=("pressure_reduced", "protected_relieved", "exposed"),
        tracks_enemy_relocation=True,
    ),
    "CovertBypass": PatternAdapter(
        name="CovertBypass",
        chinese_name="暗度陈仓",
        obligations=("C131", "C132"),
        stimulus_actor_key="covert_force",
        enemy_force_key="blocker",
        exploit_force_key="covert_force",
        primary_target_key="target",
        decoy_target_key="rear_region",
        stimulus_derives=("concealed", "covert_ready", "undetected"),
        shift_derives=("bypassed", "rear_reached", "flank_complete"),
        window_derives=("target_exposed", "exposed", "rear_reached"),
        tracks_enemy_relocation=False,
    ),
    "Trap": PatternAdapter(
        name="Trap",
        chinese_name="关门捉贼",
        obligations=("C141", "C142"),
        stimulus_actor_key="lure",
        enemy_force_key="enemy",
        exploit_force_key="trap_force",
        primary_target_key="objective",
        decoy_target_key="way_out",
        stimulus_derives=("enemy_committed", "committed", "lured_in"),
        shift_derives=("enemy_isolated", "way_out_closed", "trapped"),
        window_derives=("enemy_isolated", "exposed", "trapped"),
        tracks_enemy_relocation=False,
    ),
}


@dataclass
class ResolvedRoles:
    pattern: str
    adapter: PatternAdapter
    stimulus_actors: list[str]
    enemy_forces: list[str]
    primary_enemy_force: str | None
    exploit_forces: list[str]
    primary_target: str | None
    decoy_target: str | None
    protected_asset: str | None
    trigger_transitions: list[str]
    exploit_phases: list[str]
    release_transitions: list[str]
    derive_mapping: dict[str, str | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern": self.pattern,
            "chinese_name": self.adapter.chinese_name,
            "obligations": list(self.adapter.obligations),
            "stimulus_actors": self.stimulus_actors,
            "enemy_forces": self.enemy_forces,
            "primary_enemy_force": self.primary_enemy_force,
            "exploit_forces": self.exploit_forces,
            "primary_target": self.primary_target,
            "decoy_target": self.decoy_target,
            "protected_asset": self.protected_asset,
            "trigger_transitions": self.trigger_transitions,
            "exploit_phases": self.exploit_phases,
            "release_transitions": self.release_transitions,
            "derive_mapping": self.derive_mapping,
        }


def load_custom_adapter(path: str | Path) -> PatternAdapter:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Adapter file not found: {p}")
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
    elif p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"Adapter {p.name} is YAML, but PyYAML is not installed. "
                "Install `stratkit[yaml]` or supply a .json adapter."
            ) from exc
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported adapter extension {p.suffix}; expected .json or .yaml/.yml")

    return PatternAdapter(
        name=str(raw["name"]),
        chinese_name=str(raw.get("chinese_name", raw["name"])),
        obligations=tuple(raw.get("obligations", ())),
        stimulus_actor_key=raw.get("stimulus_actor_key"),
        enemy_force_key=raw.get("enemy_force_key"),
        exploit_force_key=raw.get("exploit_force_key"),
        primary_target_key=raw.get("primary_target_key"),
        decoy_target_key=raw.get("decoy_target_key"),
        protected_asset_key=raw.get("protected_asset_key"),
        stimulus_derives=tuple(raw.get("stimulus_derives", ())),
        shift_derives=tuple(raw.get("shift_derives", ())),
        window_derives=tuple(raw.get("window_derives", ())),
        punish_phases=tuple(raw.get("punish_phases", ("caught", "punished", "intercepted"))),
        tracks_enemy_relocation=bool(raw.get("tracks_enemy_relocation", True)),
    )


def get_adapter(pattern_name: str | None, custom_adapter: PatternAdapter | None = None) -> PatternAdapter:
    if custom_adapter is not None:
        return custom_adapter
    if pattern_name and pattern_name in BUILTIN_ADAPTERS:
        return BUILTIN_ADAPTERS[pattern_name]
    raise ValueError(
        f"Unsupported stratagem pattern {pattern_name!r}. "
        f"Built-in patterns: {', '.join(sorted(BUILTIN_ADAPTERS))}. "
        "Supply --adapter <custom.json|yaml> for custom patterns."
    )


def _pick_derive(derives: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in derives:
            return c
    return None


def _is_trigger_transition(
    t: TransitionNode,
    stim_actors: set[str],
    enemy_forces: set[str],
    phases: dict[str, Any] | None = None,
) -> bool:
    """Identify transitions that execute the stratagem's inducing/diverting trigger."""
    if not stim_actors:
        return False
    ev_names = expr_identifiers(t.event_raw)
    if not (t.event and (ev_names & stim_actors)):
        return False
    # Collect actions on the transition itself AND on entered phases
    actions = list(t.actions)
    if phases:
        for q in t.outputs:
            ph = phases.get(q)
            if ph is not None:
                actions.extend(ph.actions)
    for c in actions:
        if c.name in ("retarget", "move", "attack", "retreat") and c.args and c.args[0] in enemy_forces:
            return True
    if not any("regroup" in x.lower() for x in [t.id, *t.outputs]):
        return any(c.args and c.args[0] in enemy_forces for c in actions)
    return False


def resolve_roles(doc: StratDoc, custom_adapter: PatternAdapter | None = None) -> ResolvedRoles:
    """Resolve concrete world entities, transitions, and derives from a StratDoc via its PatternAdapter."""
    adapter = get_adapter(doc.intent.pattern, custom_adapter)
    b = doc.intent.pattern_bindings

    def _bound(key: str | None) -> str | None:
        return b.get(key) if key else None

    stim_primary = _bound(adapter.stimulus_actor_key)
    enemy_primary = _bound(adapter.enemy_force_key)
    exploit_primary = _bound(adapter.exploit_force_key)
    target_primary = _bound(adapter.primary_target_key) or doc.primary_target
    decoy_target = _bound(adapter.decoy_target_key)
    protected_asset = _bound(adapter.protected_asset_key)

    # Also collect any additional forces with matching role (e.g., multi-bait maps like twolayer)
    stim_actors: list[str] = [stim_primary] if stim_primary else []
    for ename, ent in doc.world.items():
        if ent.kind == "force" and ent.properties.get("side") == "ally":
            role = ent.properties.get("role", "")
            if role in ("bait", "decoy", "feint", "lure") and ename not in stim_actors:
                stim_actors.append(ename)

    exploit_forces: list[str] = [exploit_primary] if exploit_primary else []
    for ename, ent in doc.world.items():
        if ent.kind == "force" and ent.properties.get("side") == "ally":
            role = ent.properties.get("role", "")
            if role in ("strike", "main_attack", "strike_force", "assault") and ename not in exploit_forces:
                exploit_forces.append(ename)

    enemy_forces: list[str] = [
        ename
        for ename, ent in doc.world.items()
        if ent.kind == "force" and ent.properties.get("side") == "enemy"
    ]
    if enemy_primary and enemy_primary not in enemy_forces:
        enemy_forces.insert(0, enemy_primary)

    # Exploit phases: phases ordering exploit_force to attack primary_target
    exploit_phases: list[str] = []
    for pid, ph in doc.phases.items():
        for act in ph.actions:
            if act.name == "attack" and len(act.args) >= 2:
                if act.args[0] in exploit_forces and act.args[1] == target_primary:
                    exploit_phases.append(pid)
                    break

    exploit_set = set(exploit_phases)
    release_transitions = [
        t.id
        for t in doc.transitions
        if (set(t.outputs) & exploit_set) and not (set(t.inputs) & exploit_set)
    ]

    # Trigger transitions: transitions triggered by stimulus actor(s) that act on enemy force(s)
    stim_set = set(stim_actors)
    enemy_set = set(enemy_forces)
    trigger_transitions = [t.id for t in doc.transitions if _is_trigger_transition(t, stim_set, enemy_set, doc.phases)]
    # For patterns without enemy relocation action (e.g., CovertBypass/Trap), fall back to event mentioning stimulus actor
    if not trigger_transitions and not adapter.tracks_enemy_relocation and stim_set:
        trigger_transitions = [
            t.id for t in doc.transitions if t.event and (expr_identifiers(t.event_raw) & stim_set)
        ]

    derive_map = {
        "stimulus": _pick_derive(doc.derives, adapter.stimulus_derives),
        "shift": _pick_derive(doc.derives, adapter.shift_derives),
        "window": _pick_derive(doc.derives, adapter.window_derives),
    }

    return ResolvedRoles(
        pattern=doc.intent.pattern or adapter.name,
        adapter=adapter,
        stimulus_actors=stim_actors,
        enemy_forces=enemy_forces,
        primary_enemy_force=enemy_primary or (enemy_forces[0] if enemy_forces else None),
        exploit_forces=exploit_forces,
        primary_target=target_primary,
        decoy_target=decoy_target,
        protected_asset=protected_asset,
        trigger_transitions=trigger_transitions,
        exploit_phases=exploit_phases,
        release_transitions=release_transitions,
        derive_mapping=derive_map,
    )
