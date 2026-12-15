"""`stratkit trace record` and `stratkit trace diagnose`: canonical trace recording & causal funnel."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from stratkit import TRACE_SCHEMA_VERSION
from stratkit.config import SiteConfig
from stratkit.output import EXIT_ERROR, EXIT_OK, CommandResult, emit, format_table
from stratkit.patterns import load_custom_adapter, resolve_roles
from stratkit.runtime.bridge import BridgeError, run_worker
from stratkit.strat_parser import parse_strat_file


def _resolve_roles_for_trace(scenario: Path, strat_path: Path | None, adapter_path: Path | None) -> dict[str, Any]:
    if strat_path is None:
        raise ValueError("Pass `--strat <FILE.strat>` so stratkit can resolve pattern roles and semantics derives.")
    custom = load_custom_adapter(adapter_path) if adapter_path else None
    doc = parse_strat_file(strat_path)
    return resolve_roles(doc, custom).to_dict()


def run_trace_record(
    scenario: Path,
    strat_path: Path,
    policy: str,
    output_path: Path,
    cfg: SiteConfig,
    engine: str,
    episodes: int,
    seed: int,
    every: int,
    label: str | None,
    model_dir: Path | None,
    config_path: Path | None,
    adapter_path: Path | None,
    release_step: int | None,
    episode_limit: int | None,
    step_mul: int | None,
    no_monitor: bool,
    as_json: bool,
) -> int:
    if not cfg.stratagem_marl_dir:
        return emit(
            CommandResult(
                command="trace record",
                ok=False,
                exit_code=EXIT_ERROR,
                error="stratagem_marl_dir is not configured in stratkit.toml.",
            ),
            as_json,
        )
    if policy == "qmix" and not (model_dir and config_path and cfg.pymarl2_dir):
        return emit(
            CommandResult(
                command="trace record",
                ok=False,
                exit_code=EXIT_ERROR,
                error="`--policy qmix` requires `--model`, `--run-config`, and `pymarl2_dir` configured in stratkit.toml.",
            ),
            as_json,
        )
    try:
        roles_info = _resolve_roles_for_trace(scenario, strat_path, adapter_path)
    except Exception as exc:
        return emit(CommandResult(command="trace record", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    payload: dict[str, Any] = {
        "scenario": str(scenario.resolve()),
        "strat_path": str(strat_path.resolve()),
        "policy": policy,
        "engine": engine,
        "episodes": episodes,
        "seed": seed,
        "every": every,
        "label": label or f"{policy} ({engine})",
        "roles": roles_info,
        "marl_dir": str(cfg.stratagem_marl_dir.resolve()),
        "pymarl2_dir": str(cfg.pymarl2_dir.resolve()) if cfg.pymarl2_dir else None,
        "model_dir": str(model_dir.resolve()) if model_dir else None,
        "config_path": str(config_path.resolve()) if config_path else None,
        "release_step": release_step,
        "episode_limit": episode_limit,
        "step_mul": step_mul,
        "no_monitor": no_monitor,
    }
    try:
        raw = run_worker(
            python_exe=cfg.sc2te_python,
            env_label="sc2te",
            worker_module="stratkit.runtime.sc2_trace_worker",
            payload=payload,
            cfg=cfg,
            timeout=max(180, episodes * 60),
        )
    except BridgeError as exc:
        return emit(CommandResult(command="trace record", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    trace_doc = raw["trace"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(trace_doc, ensure_ascii=False), encoding="utf-8")

    s = trace_doc["summary"]
    res = CommandResult(
        command="trace record",
        ok=True,
        exit_code=EXIT_OK,
        summary={
            "scenario": trace_doc["scenario"],
            "pattern": roles_info["pattern"],
            "engine": engine,
            "policy": policy,
            **s,
        },
        artifacts={"trace_json": str(output_path.resolve())},
    )
    lines = [
        f"Recorded {s['episodes']} episodes -> {output_path} ({trace_doc['scenario']}, {policy}, engine={engine})",
        f"  Wins: {s['wins']}/{s['episodes']} ({s['win_rate']:.1%}) | Trigger fired: {s['trigger_fired_episodes']}/{s['episodes']} "
        f"| First hit: {s['first_hit_episodes']}/{s['episodes']} | Mean λ(wins): {s.get('mean_lam_in_wins')}",
        f"  Verdicts: {s['verdicts']} | In wins: {s['verdicts_in_wins']}",
    ]
    return emit(res, as_json, lines)


def diagnose_trace_doc(doc: dict[str, Any], source_name: str) -> dict[str, Any]:
    if doc.get("schema") != TRACE_SCHEMA_VERSION:
        raise ValueError(
            f"{source_name}: unsupported trace schema {doc.get('schema')!r} (expected {TRACE_SCHEMA_VERSION!r})."
        )
    eps = doc["episodes"]
    n = max(1, len(eps))
    wins = [e for e in eps if e["won"]]
    trig = sum(1 for e in eps if e.get("trigger_fired"))
    # Guard away at first hit or shifted via monitor
    guard = (doc.get("roles") or {}).get("primary_enemy_force")
    shifted = 0
    for e in eps:
        mon = e.get("monitor")
        r_key = (mon or {}).get("derive_mapping", {}).get("shift") if mon else None
        if r_key and mon["first"].get(r_key) is not None:
            shifted += 1
        elif e.get("first_hit") and guard and guard in e["first_hit"]["guards"]:
            if e["first_hit"]["guards"][guard]["away"] >= 0.5:
                shifted += 1
    hit = sum(1 for e in eps if e.get("first_hit") is not None)
    strict_wins = sum(
        1 for e in wins
        if (e.get("monitor") and e["monitor"].get("strict") is True)
        or (not e.get("monitor") and e.get("verdict") == "stratagem_raid")
    )
    outcomes = dict(Counter(e.get("outcome") for e in eps))
    verdicts = dict(Counter(e.get("verdict") for e in eps))

    # Diagnose primary bottleneck along the 4-stage causal funnel
    if len(eps) == 0:
        bottleneck = "no_episodes"
    elif len(wins) == len(eps) and strict_wins == len(eps):
        bottleneck = "none (100% strict stratagem wins)"
    elif trig / n < 0.25:
        bottleneck = "stage1_trigger_exploration (trigger rarely fires)"
    elif hit / max(1, trig) < 0.4:
        bottleneck = "stage3_exploit_initiation (trigger fires, but exploit force rarely hits target — check obs_plan_phase / vision)"
    elif len(wins) / max(1, hit) < 0.5:
        bottleneck = "stage4_finishing (target hit, but fails to destroy before recall/timeout)"
    elif len(wins) > 0 and strict_wins / len(wins) < 0.5:
        bottleneck = "non_stratagem_wins (winning via frontal assault or killing defenders instead of stratagem)"
    else:
        bottleneck = "partial_or_unstable"

    return {
        "source": source_name,
        "scenario": doc["scenario"],
        "pattern": (doc.get("roles") or {}).get("pattern", "?"),
        "policy": doc["policy"],
        "engine": doc["engine"],
        "episodes": len(eps),
        "funnel": {
            "1_trigger_fired": trig,
            "2_enemy_shifted": shifted,
            "3_target_hit": hit,
            "4_won": len(wins),
            "5_strict_stratagem_won": strict_wins,
        },
        "win_rate": round(len(wins) / n, 4) if eps else None,
        "strict_rate_in_wins": round(strict_wins / len(wins), 4) if wins else None,
        "mean_lam_in_wins": doc.get("summary", {}).get("mean_lam_in_wins"),
        "max_target_decay": doc.get("summary", {}).get("max_target_decay"),
        "outcomes": outcomes,
        "verdicts": verdicts,
        "bottleneck": bottleneck,
    }


def run_trace_diagnose(trace_files: list[Path], as_json: bool) -> int:
    diags = []
    findings = []
    for p in trace_files:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            d = diagnose_trace_doc(doc, p.name)
            diags.append(d)
            if d["max_target_decay"] and d["max_target_decay"] > 0.0005:
                findings.append({
                    "severity": "warn",
                    "location": p.name,
                    "message": f"Target self-decay detected ({d['max_target_decay']}/step, likely off-creep Zerg structure).",
                })
        except Exception as exc:
            return emit(CommandResult(command="trace diagnose", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    rows = [
        [
            d["source"],
            d["pattern"],
            d["policy"],
            f"{d['funnel']['1_trigger_fired']}/{d['episodes']}",
            f"{d['funnel']['2_enemy_shifted']}/{d['episodes']}",
            f"{d['funnel']['3_target_hit']}/{d['episodes']}",
            f"{d['funnel']['4_won']}/{d['episodes']}",
            f"{d['funnel']['5_strict_stratagem_won']}/{d['funnel']['4_won']}",
            str(d["mean_lam_in_wins"]) if d["mean_lam_in_wins"] is not None else "-",
            d["bottleneck"],
        ]
        for d in diags
    ]
    res = CommandResult(
        command="trace diagnose",
        ok=True,
        exit_code=EXIT_OK,
        summary={"traces": len(diags)},
        findings=findings,
        data=diags,
    )
    lines = format_table(
        ["Trace", "Pattern", "Policy", "1.Trig", "2.Shift", "3.Hit", "4.Win", "Strict", "λ", "Bottleneck"],
        rows,
    )
    return emit(res, as_json, lines)
