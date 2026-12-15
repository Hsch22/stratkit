"""Zero-dependency StratagemDSL (.strat) structural parser and SC2 unit taxonomy.

Parses .strat source files on any machine (without requiring StratagemDSL-RL installed)
for static cross-pattern auditing, counterfactual generation, binding extraction,
and air/ground unit classification.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# StarCraft II flying unit types (do not require ground pathability)
SC2_AIR_UNITS: frozenset[str] = frozenset({
    # Terran
    "Banshee", "Battlecruiser", "Liberator", "LiberatorAG", "Medivac",
    "Raven", "VikingFighter", "PointDefenseDrone", "AutoTurretFlying",
    # Protoss
    "Carrier", "Interceptor", "Mothership", "MothershipCore", "Observer",
    "Oracle", "Phoenix", "Tempest", "VoidRay", "WarpPrism", "WarpPrismPhasing",
    # Zerg
    "BroodLord", "Corruptor", "Mutalisk", "Overlord", "OverlordTransport",
    "Overseer", "Viper",
})

# Standard SC2 structures (assets / buildings)
SC2_BUILDINGS: frozenset[str] = frozenset({
    "CommandCenter", "OrbitalCommand", "PlanetaryFortress", "Barracks", "Factory",
    "Starport", "SupplyDepot", "Bunker", "MissileTurret", "EngineeringBay",
    "Nexus", "Gateway", "WarpGate", "CyberneticsCore", "RoboticsFacility",
    "Stargate", "Pylon", "PhotonCannon", "ShieldBattery", "Forge",
    "Hatchery", "Lair", "Hive", "SpawningPool", "RoachWarren", "BanelingNest",
    "HydraliskDen", "Spire", "NydusNetwork", "NydusCanal", "SpineCrawler",
    "SporeCrawler", "EvolutionChamber", "InfestationPit", "UltraliskCavern",
})

BASE_MAP_RE = re.compile(r"assets/base_maps/([A-Za-z0-9_'.-]+\.SC2Map)")


@dataclass
class ActionCall:
    name: str
    args: list[str]
    raw: str


@dataclass
class WorldEntity:
    kind: str  # force | asset | region
    name: str
    properties: dict[str, str] = field(default_factory=dict)


@dataclass
class IntentBlock:
    pattern: str | None = None
    pattern_bindings: dict[str, str] = field(default_factory=dict)
    primary: str | None = None
    secondary: str | None = None
    success: str | None = None
    failure: str | None = None


@dataclass
class PhaseNode:
    id: str
    purpose: str = ""
    repeatable: bool = False
    terminal: str | None = None  # success | failure | None
    actors: list[str] = field(default_factory=list)
    focus: list[str] = field(default_factory=list)
    actions: list[ActionCall] = field(default_factory=list)


@dataclass
class PlaceNode:
    id: str
    purpose: str = ""
    initial: int = 0
    capacity: int | None = None


@dataclass
class TransitionNode:
    id: str
    inputs: list[str]  # plain place ids (read arcs stripped of leading '?')
    read_arcs: list[str]  # place ids that had leading '?'
    outputs: list[str]
    event: ActionCall | None = None
    event_raw: str | None = None
    when_raw: str | None = None
    actions: list[ActionCall] = field(default_factory=list)
    priority: int | None = None
    # Exact character spans in original source for lossless editing (e.g., counterfactual generation)
    span: tuple[int, int] = (0, 0)
    body_span: tuple[int, int] = (0, 0)
    when_span: tuple[int, int] | None = None


@dataclass
class BindingEntry:
    name: str
    kind: str  # unit_group | unit | circle | rect | setup | other
    owner: int | None = None
    unit_types: list[tuple[str, int]] = field(default_factory=list)  # [(unit_type, count), ...]
    point: tuple[float, float] | None = None
    radius: float | None = None
    raw: str = ""

    @property
    def is_air_only(self) -> bool:
        return bool(self.unit_types) and all(ut in SC2_AIR_UNITS for ut, _ in self.unit_types)

    @property
    def has_ground_units(self) -> bool:
        if not self.unit_types:
            return False
        return any(ut not in SC2_AIR_UNITS for ut, _ in self.unit_types)

    @property
    def total_count(self) -> int:
        return sum(c for _, c in self.unit_types)


@dataclass
class StratDoc:
    path: Path | None
    source: str
    name: str
    base_map_rel: str | None
    world: dict[str, WorldEntity]
    intent: IntentBlock
    derives: dict[str, str]
    start_places: list[str]
    places: dict[str, PlaceNode]
    phases: dict[str, PhaseNode]
    transitions: list[TransitionNode]
    bindings: dict[str, BindingEntry]
    name_span: tuple[int, int] = (0, 0)

    @property
    def primary_target(self) -> str | None:
        if not self.intent.primary:
            return None
        m = re.search(r"\b(?:destroyed|defeated)\s*\(\s*([A-Za-z_]\w*)\s*\)", self.intent.primary)
        return m.group(1) if m else None


def _mask_comments(src: str) -> str:
    """Replace // and /* */ comments with spaces (preserving newlines & char indices)."""
    out = list(src)
    n = len(src)
    i = 0
    in_str = False
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


def _find_matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    in_str = False
    i = open_idx
    n = len(s)
    while i < n:
        ch = s[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    raise ValueError(f"Unclosed '{{' at offset {open_idx}")


def _split_top_statements(block: str, base_offset: int = 0) -> list[tuple[str, int, int]]:
    """Split a brace block into top-level statements (ending with ';' or matching '}')."""
    out: list[tuple[str, int, int]] = []
    n = len(block)
    i = 0
    while i < n:
        while i < n and block[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        depth_brace = 0
        depth_paren = 0
        depth_brack = 0
        in_str = False
        while i < n:
            ch = block[i]
            if in_str:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "(":
                    depth_paren += 1
                elif ch == ")":
                    depth_paren -= 1
                elif ch == "[":
                    depth_brack += 1
                elif ch == "]":
                    depth_brack -= 1
                elif ch == "{":
                    depth_brace += 1
                elif ch == "}":
                    depth_brace -= 1
                    if depth_brace == 0 and depth_paren == 0 and depth_brack == 0:
                        i += 1
                        # Consume optional trailing ';'
                        while i < n and block[i] in " \t":
                            i += 1
                        if i < n and block[i] == ";":
                            i += 1
                        break
                elif ch == ";" and depth_brace == 0 and depth_paren == 0 and depth_brack == 0:
                    i += 1
                    break
            i += 1
        stmt = block[start:i].strip()
        if stmt:
            out.append((stmt, base_offset + start, base_offset + i))
    return out


def _parse_call(expr: str) -> ActionCall | None:
    expr = expr.strip().rstrip(";").strip()
    m = re.match(r"^([A-Za-z_]\w*)\s*\((.*)\)$", expr, re.S)
    if not m:
        return None
    name, arg_str = m.group(1), m.group(2).strip()
    args: list[str] = []
    if arg_str:
        cur: list[str] = []
        depth = 0
        in_str = False
        escaped = False
        for ch in arg_str:
            if in_str:
                cur.append(ch)
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                    cur.append(ch)
                elif ch in "([{":
                    depth += 1
                    cur.append(ch)
                elif ch in ")]}":
                    depth -= 1
                    cur.append(ch)
                elif ch == "," and depth == 0:
                    args.append("".join(cur).strip())
                    cur = []
                else:
                    cur.append(ch)
        if cur:
            args.append("".join(cur).strip())
    return ActionCall(name=name, args=args, raw=expr)


def _extract_do_actions(body: str) -> list[ActionCall]:
    calls: list[ActionCall] = []
    for m in re.finditer(r"\bdo(?:\s+(?:parallel|sequence))?\s*\{", body):
        open_i = m.end() - 1
        close_i = _find_matching_brace(body, open_i)
        inner = body[open_i + 1 : close_i]
        for stmt, _, _ in _split_top_statements(inner):
            if re.match(r"^(?:parallel|sequence)\s*\{", stmt):
                calls.extend(_extract_do_actions("do " + stmt))
            else:
                c = _parse_call(stmt)
                if c:
                    calls.append(c)
    return calls


def _parse_world(body: str) -> dict[str, WorldEntity]:
    entities: dict[str, WorldEntity] = {}
    for stmt, _, _ in _split_top_statements(body):
        m = re.match(r"^(force|asset|region)\s+([A-Za-z_]\w*)\s*(?:\{(.*)\})?\s*;?$", stmt, re.S)
        if not m:
            continue
        kind, name, inner = m.group(1), m.group(2), m.group(3) or ""
        props: dict[str, str] = {}
        for pm in re.finditer(r"([A-Za-z_]\w*)\s*=\s*(\"[^\"]*\"|[A-Za-z0-9_.-]+)\s*;", inner):
            props[pm.group(1)] = pm.group(2).strip('"')
        entities[name] = WorldEntity(kind=kind, name=name, properties=props)
    return entities


def _parse_intent(body: str) -> IntentBlock:
    intent = IntentBlock()
    for stmt, _, _ in _split_top_statements(body):
        pm = re.match(r"^pattern\s+([A-Za-z_]\w*)\s*\{(.*)\}\s*;?$", stmt, re.S)
        if pm:
            intent.pattern = pm.group(1)
            for bm in re.finditer(r"([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*;", pm.group(2)):
                intent.pattern_bindings[bm.group(1)] = bm.group(2)
            continue
        for field_name in ("primary", "secondary", "success", "failure"):
            fm = re.match(rf"^{field_name}\s+(.*?)\s*;$", stmt, re.S)
            if fm:
                setattr(intent, field_name, " ".join(fm.group(1).split()))
                break
    return intent


def _parse_semantics(body: str) -> dict[str, str]:
    derives: dict[str, str] = {}
    for stmt, _, _ in _split_top_statements(body):
        m = re.match(r"^derive\s+([A-Za-z_]\w*)\s*=\s*(.*?)\s*;$", stmt, re.S)
        if m:
            derives[m.group(1)] = " ".join(m.group(2).split())
    return derives


def _parse_plan(body: str, base_offset: int) -> tuple[list[str], dict[str, PlaceNode], dict[str, PhaseNode], list[TransitionNode]]:
    starts: list[str] = []
    places: dict[str, PlaceNode] = {}
    phases: dict[str, PhaseNode] = {}
    transitions: list[TransitionNode] = []

    for stmt, st_start, st_end in _split_top_statements(body, base_offset):
        sm = re.match(r"^start\s*\[(.*?)\]\s*;$", stmt, re.S)
        if sm:
            starts = [x.strip() for x in sm.group(1).split(",") if x.strip()]
            continue
        plm = re.match(r"^place\s+([A-Za-z_]\w*)\s*\{(.*)\}\s*;?$", stmt, re.S)
        if plm:
            pid, inner = plm.group(1), plm.group(2)
            purp = re.search(r'purpose\s+"([^"]*)"', inner)
            init = re.search(r"\binitial\s+(\d+)\s*;", inner)
            cap = re.search(r"\bcapacity\s+(\d+)\s*;", inner)
            places[pid] = PlaceNode(
                id=pid,
                purpose=purp.group(1) if purp else "",
                initial=int(init.group(1)) if init else 0,
                capacity=int(cap.group(1)) if cap else None,
            )
            continue
        phm = re.match(r"^phase\s+([A-Za-z_]\w*)\s*\{(.*)\}\s*;?$", stmt, re.S)
        if phm:
            pid, inner = phm.group(1), phm.group(2)
            purp = re.search(r'purpose\s+"([^"]*)"', inner)
            term = re.search(r"\bterminal\s+(success|failure)\s*;", inner)
            rep = bool(re.search(r"\brepeatable\s*;", inner))
            act = re.search(r"\bactors\s*\[(.*?)\]\s*;", inner, re.S)
            foc = re.search(r"\bfocus\s*\[(.*?)\]\s*;", inner, re.S)
            phases[pid] = PhaseNode(
                id=pid,
                purpose=purp.group(1) if purp else "",
                repeatable=rep,
                terminal=term.group(1) if term else None,
                actors=[x.strip() for x in act.group(1).split(",") if x.strip()] if act else [],
                focus=[x.strip() for x in foc.group(1).split(",") if x.strip()] if foc else [],
                actions=_extract_do_actions(inner),
            )
            continue
        tm = re.match(r"^transition\s+([A-Za-z_]\w*)\s*:\s*([^{]+?)\s*->\s*([^{]+?)\s*\{", stmt, re.S)
        if tm:
            tid = tm.group(1)
            lhs_raw = [x.strip() for x in tm.group(2).split(",") if x.strip()]
            rhs_raw = [x.strip() for x in tm.group(3).split(",") if x.strip()]
            inputs: list[str] = []
            read_arcs: list[str] = []
            for item in lhs_raw:
                if item.startswith("?"):
                    name = item[1:].strip()
                    inputs.append(name)
                    read_arcs.append(name)
                else:
                    inputs.append(item)
            open_local = tm.end() - 1
            close_local = _find_matching_brace(stmt, open_local)
            inner = stmt[open_local + 1 : close_local]
            body_abs_start = st_start + open_local + 1
            body_abs_end = st_start + close_local

            ev_call = None
            ev_raw = None
            when_raw = None
            when_span = None
            prio = None

            for substmt, sub_s, sub_e in _split_top_statements(inner, body_abs_start):
                om = re.match(r"^on\s+(.*?)\s*;$", substmt, re.S)
                if om:
                    ev_raw = " ".join(om.group(1).split())
                    ev_call = _parse_call(ev_raw)
                    continue
                wm = re.match(r"^when\s+(.*?)\s*;$", substmt, re.S)
                if wm:
                    when_raw = " ".join(wm.group(1).split())
                    when_span = (sub_s, sub_e)
                    continue
                prm = re.match(r"^priority\s+(-?\d+)\s*;$", substmt)
                if prm:
                    prio = int(prm.group(1))
                    continue

            transitions.append(
                TransitionNode(
                    id=tid,
                    inputs=inputs,
                    read_arcs=read_arcs,
                    outputs=rhs_raw,
                    event=ev_call,
                    event_raw=ev_raw,
                    when_raw=when_raw,
                    actions=_extract_do_actions(inner),
                    priority=prio,
                    span=(st_start, st_end),
                    body_span=(body_abs_start, body_abs_end),
                    when_span=when_span,
                )
            )
    return starts, places, phases, transitions


def _parse_bindings(body: str) -> dict[str, BindingEntry]:
    out: dict[str, BindingEntry] = {}
    for stmt, _, _ in _split_top_statements(body):
        m = re.match(r"^([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*\((.*)\)\s*;$", stmt, re.S)
        if not m:
            continue
        name, kind, args_s = m.group(1), m.group(2), m.group(3)
        owner_m = re.search(r"\bowner\s*=\s*(\d+)", args_s)
        owner = int(owner_m.group(1)) if owner_m else None
        pt_m = re.search(r"(?:spawn|at|center)\s*=\s*point_xy\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)", args_s)
        point = (float(pt_m.group(1)), float(pt_m.group(2))) if pt_m else None
        rad_m = re.search(r"\bradius\s*=\s*([-\d.]+)", args_s)
        radius = float(rad_m.group(1)) if rad_m else None

        unit_types: list[tuple[str, int]] = []
        comp_m = re.search(r"\bcomposition\s*=\s*\[(.*?)\]", args_s, re.S)
        if comp_m:
            for um in re.finditer(r"unit\s*\(([^)]*)\)", comp_m.group(1)):
                uargs = um.group(1)
                ut_m = re.search(r'unit_type\s*=\s*"([^"]+)"', uargs)
                ct_m = re.search(r"\bcount\s*=\s*(\d+)", uargs)
                if ut_m:
                    unit_types.append((ut_m.group(1), int(ct_m.group(1)) if ct_m else 1))
        else:
            ut_m = re.search(r'unit_type\s*=\s*"([^"]+)"', args_s)
            ct_m = re.search(r"\bcount\s*=\s*(\d+)", args_s)
            if ut_m:
                unit_types.append((ut_m.group(1), int(ct_m.group(1)) if ct_m else 1))

        out[name] = BindingEntry(
            name=name,
            kind=kind,
            owner=owner,
            unit_types=unit_types,
            point=point,
            radius=radius,
            raw=stmt,
        )
    return out


def parse_strat_text(source: str, path: Path | None = None) -> StratDoc:
    base_m = BASE_MAP_RE.search(source)
    base_map_rel = f"assets/base_maps/{base_m.group(1)}" if base_m else None

    masked = _mask_comments(source)
    strat_m = re.search(r"\bstrategy\s+([A-Za-z_]\w*)\s*\{", masked)
    if not strat_m:
        raise ValueError(f"Missing `strategy <Name> {{ ... }}` block{f' in {path}' if path else ''}")
    strat_name = strat_m.group(1)
    name_span = strat_m.span(1)
    open_i = strat_m.end() - 1
    close_i = _find_matching_brace(masked, open_i)
    top_body = masked[open_i + 1 : close_i]
    top_offset = open_i + 1

    world: dict[str, WorldEntity] = {}
    intent = IntentBlock()
    derives: dict[str, str] = {}
    starts: list[str] = []
    places: dict[str, PlaceNode] = {}
    phases: dict[str, PhaseNode] = {}
    transitions: list[TransitionNode] = []
    bindings: dict[str, BindingEntry] = {}

    for stmt, st_s, _ in _split_top_statements(top_body, top_offset):
        bm = re.match(r"^(world|intent|semantics|plan|binding\s+\w+)\s*\{", stmt)
        if not bm:
            continue
        sec = bm.group(1)
        sec_open = bm.end() - 1
        sec_close = _find_matching_brace(stmt, sec_open)
        inner = stmt[sec_open + 1 : sec_close]
        inner_offset = st_s + sec_open + 1
        if sec == "world":
            world = _parse_world(inner)
        elif sec == "intent":
            intent = _parse_intent(inner)
        elif sec == "semantics":
            derives = _parse_semantics(inner)
        elif sec == "plan":
            starts, places, phases, transitions = _parse_plan(inner, inner_offset)
        elif sec.startswith("binding"):
            bindings.update(_parse_bindings(inner))

    return StratDoc(
        path=path,
        source=source,
        name=strat_name,
        base_map_rel=base_map_rel,
        world=world,
        intent=intent,
        derives=derives,
        start_places=starts,
        places=places,
        phases=phases,
        transitions=transitions,
        bindings=bindings,
        name_span=name_span,
    )


def parse_strat_file(path: str | Path) -> StratDoc:
    p = Path(path).resolve()
    return parse_strat_text(p.read_text(encoding="utf-8"), path=p)


def expr_identifiers(expr: str | None) -> set[str]:
    if not expr:
        return set()
    keywords = {"and", "or", "not", "true", "false", "True", "False"}
    return {tok for tok in re.findall(r"\b[A-Za-z_]\w*\b", expr) if tok not in keywords}
