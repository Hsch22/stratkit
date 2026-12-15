"""`stratkit audit`: Cross-pattern static audit + optional full 7-layer compiler build.

Works offline (zero SC2/DSL dependencies) for:
  1. Pattern role & obligation binding check (Lure/Feint/IndirectRelief/CovertBypass/Trap/custom)
  2. Alternative enemy-relocation / shortcut path analysis (generalized beyond Lure!)
  3. Causal derive coverage check (flags missing stimulus/shift/window derives)
  4. Domain hazard checks:
     - Zerg structures placed off-creep (e.g. SpawningPool HP decay without creep fix)
     - Same-side `retarget(defenders, own_asset)` warning (plain move vulnerability in unpatched compiler)
     - Unreachable/unreferenced phases or missing terminal phases
  5. With `--full`: runs upstream 7-layer pipeline (mapinfo, check, net, graph, route, pack, strat2sc2te)
     transparently across `strat-rl` (Py3.12) and `sc2te` (Py3.10).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from stratkit.config import SiteConfig
from stratkit.output import EXIT_ERROR, EXIT_GATE_FAIL, EXIT_OK, CommandResult, emit, format_table
from stratkit.patterns import PatternAdapter, ResolvedRoles, load_custom_adapter, resolve_roles
from stratkit.strat_parser import ActionCall, StratDoc, expr_identifiers, parse_strat_file

RELOCATING_ACTIONS = frozenset({"move", "retreat", "attack", "retarget"})
ZERG_CREEP_STRUCTURES = frozenset({
    "SpawningPool", "RoachWarren", "BanelingNest", "HydraliskDen", "Spire",
    "EvolutionChamber", "InfestationPit", "UltraliskCavern", "SpineCrawler", "SporeCrawler",
})


def _reachable_places(doc: StratDoc, start: set[str]) -> set[str]:
    seen = set(start)
    frontier = list(start)
    while frontier:
        p = frontier.pop()
        for t in doc.transitions:
            if p in t.inputs:
                for q in t.outputs:
                    if q not in seen:
                        seen.add(q)
                        frontier.append(q)
    return seen


def _relocates_guard(call: ActionCall, guard: str, doc: StratDoc) -> bool:
    if call.name not in RELOCATING_ACTIONS or not call.args or call.args[0] != guard:
        return False
    if len(call.args) < 2:
        return False
    target = call.args[1]
    if call.name in ("move", "retreat"):
        return True
    ent_g = doc.world.get(guard)
    ent_t = doc.world.get(target)
    if ent_t and ent_t.kind == "region":
        return call.name == "retarget"
    if ent_g and ent_t:
        return ent_t.properties.get("side") != ent_g.properties.get("side")
    return False


def _audit_one_static(doc: StratDoc, roles: ResolvedRoles) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    adapter = roles.adapter
    fname = doc.path.name if doc.path else doc.name

    # 1. Base map header check
    if not doc.base_map_rel:
        findings.append({
            "severity": "warn",
            "code": "A001_NO_BASE_MAP_HEADER",
            "location": fname,
            "message": "No `assets/base_maps/<map>.SC2Map` header comment found; build tools may guess wrong base map.",
        })

    # 2. Structural Petri/phase sanity
    reachable_from_start = _reachable_places(doc, set(doc.start_places))
    all_terminals = {pid for pid, ph in doc.phases.items() if ph.terminal}
    if not any(ph.terminal == "success" for ph in doc.phases.values()):
        findings.append({
            "severity": "error",
            "code": "A002_NO_SUCCESS_TERMINAL",
            "location": fname,
            "message": "No `terminal success;` phase declared in plan.",
        })
    unreachable_phases = sorted(set(doc.phases) - reachable_from_start)
    if unreachable_phases:
        findings.append({
            "severity": "warn",
            "code": "A003_UNREACHABLE_PHASES",
            "location": fname,
            "message": f"Phases unreachable from start {doc.start_places}: {unreachable_phases}",
        })

    # 3. Trigger & exploit resolution check
    if not roles.trigger_transitions:
        findings.append({
            "severity": "warn",
            "code": "A004_NO_TRIGGER_TRANSITION",
            "location": fname,
            "message": f"Could not identify stratagem trigger transition for pattern `{roles.pattern}` (stimulus actors: {roles.stimulus_actors}).",
        })
    if not roles.exploit_phases:
        findings.append({
            "severity": "warn",
            "code": "A005_NO_EXPLOIT_PHASE",
            "location": fname,
            "message": f"No phase orders exploit force {roles.exploit_forces} to attack primary target `{roles.primary_target}`.",
        })

    # 4. Generalized alternative enemy-relocation / shortcut path check
    reloc_classification = {
        "guard": roles.primary_enemy_force,
        "trigger": [],
        "follow_up": [],
        "reaction": [],
        "punish": [],
        "alternative_shortcut": [],
    }
    if adapter.tracks_enemy_relocation and roles.primary_enemy_force:
        guard = roles.primary_enemy_force
        stim_set = set(roles.stimulus_actors)
        trigger_ts = set(roles.trigger_transitions)
        after_trigger = _reachable_places(
            doc,
            {q for t in doc.transitions if t.id in trigger_ts for q in t.outputs},
        )
        after_exploit = _reachable_places(doc, set(roles.exploit_phases))
        punish_set = set(adapter.punish_phases)

        for t in doc.transitions:
            acts: list[tuple[str, ActionCall]] = [(t.id, c) for c in t.actions]
            for q in t.outputs:
                if q in doc.phases:
                    acts.extend((f"phase {q}", c) for c in doc.phases[q].actions)
            hits = [(where, c) for where, c in acts if _relocates_guard(c, guard, doc)]
            # Also check same-side retarget to decoy_target (e.g. Feint `retarget(defenders, fake)`)
            for where, c in acts:
                if c.name == "retarget" and len(c.args) >= 2 and c.args[0] == guard and c.args[1] == roles.decoy_target:
                    if (where, c) not in hits:
                        hits.append((where, c))
            if not hits:
                continue
            what = "; ".join(f"{c.name}({', '.join(c.args)}) @ {w}" for w, c in hits)
            ev_names = expr_identifiers(t.event_raw)
            if t.id in trigger_ts or (stim_set and (ev_names & stim_set)):
                reloc_classification["trigger"].append(f"{t.id}: {what}")
            elif set(t.outputs) & punish_set:
                reloc_classification["punish"].append(f"{t.id}: {what}")
            elif all(p in after_trigger for p in t.inputs):
                reloc_classification["follow_up"].append(f"{t.id}: {what}")
            elif (
                t.event is not None
                and t.event.name == "unit_attacked"
                and t.event.args
                and t.event.args[0] == roles.primary_target
            ) or any(p in after_exploit for p in t.inputs):
                reloc_classification["reaction"].append(f"{t.id}: {what}")
            else:
                trig_s = f"on {t.event_raw}" if t.event_raw else "eventless"
                desc = f"{t.id} ({trig_s}, from {'/'.join(t.inputs)}): {what}"
                reloc_classification["alternative_shortcut"].append(desc)
                findings.append({
                    "severity": "warn",
                    "code": "A010_ALT_GUARD_RELOCATION",
                    "location": f"{fname}:{t.id}",
                    "message": f"Enemy `{guard}` can leave its post via non-stratagem path: {desc}. Verify necessity with counterfactual training (`stratkit cf`).",
                })

    # 5. Causal derive coverage check (for PatternMonitor runtime evaluation)
    missing_derives = [slot for slot, dname in roles.derive_mapping.items() if dname is None]
    if missing_derives:
        findings.append({
            "severity": "info",
            "code": "A020_PARTIAL_CAUSAL_DERIVES",
            "location": fname,
            "message": (
                f"Semantics block lacks explicit derive(s) for runtime causal monitor slot(s): {missing_derives} "
                f"(present derives: {sorted(doc.derives.keys())}). Add derives for full step-level causal monitoring."
            ),
        })

    # 6. Domain hazards discovered across Lure & Feint projects
    for bname, bentry in doc.bindings.items():
        for utype, _ in bentry.unit_types:
            if utype in ZERG_CREEP_STRUCTURES and "legacy-off-creep" not in doc.source:
                findings.append({
                    "severity": "info",
                    "code": "A030_ZERG_CREEP_STRUCTURE",
                    "location": f"{fname}:{bname}",
                    "message": f"Zerg structure `{utype}` decays off creep in SC2 unless Galaxy creep patch is applied; runtime monitor will auto-measure baseline decay.",
                })

    # Same-side retarget warning (Feint M1 discovery)
    for t in doc.transitions:
        for c in t.actions:
            if c.name == "retarget" and len(c.args) >= 2:
                g_ent = doc.world.get(c.args[0])
                t_ent = doc.world.get(c.args[1])
                if (
                    g_ent
                    and t_ent
                    and t_ent.kind == "asset"
                    and g_ent.properties.get("side") == t_ent.properties.get("side")
                ):
                    findings.append({
                        "severity": "info",
                        "code": "A031_SAMESIDE_RETARGET_MOVE",
                        "location": f"{fname}:{t.id}",
                        "message": f"`retarget({c.args[0]}, {c.args[1]})` targets a same-side asset; unpatched Galaxy backend compiles this to plain Move (units won't fight back en route) unless patched to A-Move-point.",
                    })

    # Count air vs ground forces
    air_forces = [name for name, b in doc.bindings.items() if b.kind in ("unit_group", "unit") and b.is_air_only]
    ground_forces = [name for name, b in doc.bindings.items() if b.kind in ("unit_group", "unit") and b.has_ground_units]
    total_units = sum(b.total_count for b in doc.bindings.values() if b.kind in ("unit_group", "unit"))

    return {
        "file": fname,
        "strategy": doc.name,
        "pattern": roles.pattern,
        "base_map": doc.base_map_rel,
        "phases": len(doc.phases),
        "places": len(doc.places),
        "transitions": len(doc.transitions),
        "total_units": total_units,
        "air_only_entities": air_forces,
        "ground_entities": ground_forces,
        "roles": roles.to_dict(),
        "relocation_audit": reloc_classification,
        "findings": findings,
        "has_errors": any(f["severity"] == "error" for f in findings),
        "has_shortcuts": bool(reloc_classification["alternative_shortcut"]),
    }


def _run_full_layers(doc: StratDoc, cfg: SiteConfig, out_root: Path, episode_limit: int | None) -> dict[str, Any]:
    if not (cfg.strat_cli and cfg.stratagem_dsl_dir and cfg.sc2te_python and cfg.stratagem_marl_dir):
        raise RuntimeError(
            "`audit --full` requires `strat_cli`, `stratagem_dsl_dir`, `sc2te_python`, and `stratagem_marl_dir` "
            "configured in stratkit.toml (run `stratkit doctor`)."
        )
    assert doc.path is not None
    if not doc.base_map_rel:
        raise RuntimeError(f"{doc.path.name} has no `assets/base_maps/...SC2Map` header comment.")
    base_map = cfg.stratagem_dsl_dir / doc.base_map_rel
    if not base_map.is_file():
        raise FileNotFoundError(f"Base map not found: {base_map}")

    strat2sc2te = cfg.stratagem_marl_dir / "tools" / "strat2sc2te.py"
    if not strat2sc2te.is_file():
        raise FileNotFoundError(f"strat2sc2te.py not found: {strat2sc2te}")

    stem = doc.path.stem
    out_dir = (out_root / stem).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sc2te_dir = (out_root / "sc2te").resolve()
    sc2te_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PATH"] = str(cfg.strat_cli.parent) + os.pathsep + env.get("PATH", "")
    if cfg.sc2_path:
        env["SC2PATH"] = str(cfg.sc2_path)
    if cfg.stormlib_path:
        env["STORMLIB_PATH"] = str(cfg.stormlib_path)
    if "legacy-off-creep" in doc.source:
        env["STRAT_NO_CREEP_FIX"] = "1"
    else:
        env.pop("STRAT_NO_CREEP_FIX", None)

    layers: list[dict[str, Any]] = []
    strat = str(cfg.strat_cli)
    strat_file = str(doc.path)
    base_s = str(base_map)
    steps = [
        ("1_mapinfo", [strat, "mapinfo", base_s, "--check", strat_file], cfg.stratagem_dsl_dir),
        ("2_check", [strat, "check", strat_file, "--pattern-report"], cfg.stratagem_dsl_dir),
        ("3_net", [strat, "net", strat_file], cfg.stratagem_dsl_dir),
        ("4_graph", [strat, "graph", strat_file, "-o", str(out_dir)], cfg.stratagem_dsl_dir),
        ("5_route", [strat, "route", strat_file, "--base-map", base_s, "-o", str(out_dir), "--strict"], cfg.stratagem_dsl_dir),
        ("6_pack", [strat, "pack", strat_file, "--base-map", base_s, "-o", str(out_dir)], cfg.stratagem_dsl_dir),
        (
            "7_sc2te",
            [
                str(cfg.sc2te_python),
                str(cfg.stratagem_marl_dir / "tools" / "strat2sc2te.py"),
                strat_file,
                "--base-map",
                base_s,
                "-o",
                str(sc2te_dir),
                *(["--limit", str(episode_limit)] if episode_limit else []),
            ],
            cfg.stratagem_dsl_dir,
        ),
    ]

    all_ok = True
    for label, cmd, cwd in steps:
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(cwd), env=env)
        log_path = out_dir / f"{label}.txt"
        log_path.write_text(proc.stdout + ("\n" + proc.stderr if proc.stderr else ""), encoding="utf-8")
        ok = proc.returncode == 0
        if not ok:
            all_ok = False
        last_line = next((l.strip() for l in reversed((proc.stdout or proc.stderr).splitlines()) if l.strip()), "")
        layers.append({"layer": label, "ok": ok, "exit_code": proc.returncode, "summary": last_line[:160], "log": str(log_path)})
        if not ok:
            break

    return {
        "all_ok": all_ok,
        "out_dir": str(out_dir),
        "sc2te_scenario": str(sc2te_dir / stem),
        "layers": layers,
    }


def run_audit(
    files: list[Path],
    cfg: SiteConfig,
    adapter_path: Path | None,
    full_build: bool,
    out_dir: Path | None,
    episode_limit: int | None,
    strict: bool,
    as_json: bool,
) -> int:
    try:
        custom = load_custom_adapter(adapter_path) if adapter_path else None
    except Exception as exc:
        return emit(CommandResult(command="audit", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    reports = []
    all_findings: list[dict[str, Any]] = []
    any_error = False
    any_warn = False

    for f in files:
        try:
            doc = parse_strat_file(f)
            roles = resolve_roles(doc, custom)
        except Exception as exc:
            return emit(
                CommandResult(command="audit", ok=False, exit_code=EXIT_ERROR, error=f"{f}: {exc}"),
                as_json,
            )
        rep = _audit_one_static(doc, roles)
        if full_build:
            try:
                build_res = _run_full_layers(doc, cfg, out_dir or Path("build"), episode_limit)
                rep["full_build"] = build_res
                if not build_res["all_ok"]:
                    rep["has_errors"] = True
                    rep["findings"].append({
                        "severity": "error",
                        "code": "A099_BUILD_LAYER_FAILED",
                        "location": f.name,
                        "message": f"Layer failed: {build_res['layers'][-1]['layer']} ({build_res['layers'][-1]['summary']})",
                    })
            except Exception as exc:
                return emit(CommandResult(command="audit", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

        reports.append(rep)
        all_findings.extend(rep["findings"])
        if rep["has_errors"]:
            any_error = True
        if any(x["severity"] == "warn" for x in rep["findings"]):
            any_warn = True

    passed = (not any_error) and (not strict or not any_warn)
    exit_code = EXIT_OK if passed else EXIT_GATE_FAIL

    rows = []
    for r in reports:
        n_err = sum(1 for x in r["findings"] if x["severity"] == "error")
        n_warn = sum(1 for x in r["findings"] if x["severity"] == "warn")
        trig = ",".join(r["roles"]["trigger_transitions"]) or "-"
        der = "/".join(
            sym if r["roles"]["derive_mapping"].get(key) else "."
            for key, sym in (("stimulus", "S"), ("shift", "R"), ("window", "W"))
        )
        build_col = "-"
        if "full_build" in r:
            build_col = "7/7 OK" if r["full_build"]["all_ok"] else f"FAIL@{r['full_build']['layers'][-1]['layer']}"
        rows.append([
            r["file"],
            r["pattern"],
            f"{r['phases']}p/{r['transitions']}t",
            r["total_units"],
            trig,
            der,
            len(r["relocation_audit"]["alternative_shortcut"]),
            build_col,
            f"{n_err}E/{n_warn}W",
        ])

    res = CommandResult(
        command="audit",
        ok=passed,
        exit_code=exit_code,
        summary={
            "maps": len(reports),
            "errors": sum(1 for x in all_findings if x["severity"] == "error"),
            "warnings": sum(1 for x in all_findings if x["severity"] == "warn"),
            "maps_with_shortcuts": sum(1 for r in reports if r["has_shortcuts"]),
            "full_build": full_build,
        },
        findings=all_findings,
        data=reports,
    )
    lines = format_table(
        ["File", "Pattern", "Plan", "Units", "Trigger", "Derives(S/R/W)", "AltPath", "Build", "Issues"],
        rows,
    )
    for fnd in all_findings:
        if fnd["severity"] in ("error", "warn"):
            lines.append(f"  [{fnd['severity'].upper()}] {fnd['location']} ({fnd['code']}): {fnd['message']}")
    return emit(res, as_json, lines)
