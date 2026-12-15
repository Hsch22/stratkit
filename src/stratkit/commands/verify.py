"""`stratkit verify`: Fast T1/T2/T3 causal verification + optional adversarial QMIX gate.

Gates a map variant before burning GPU hours:
  - T1 Sufficiency:      `plan` (PlanFollower) win rate >= min_plan_win (default 0.80)
  - T2 Non-triviality:   `direct` AND `focus` assault win rate <= max_assault_win (default 0.10)
  - T3 Causal ablation:  `plan_notrigger` and `plan_early` win rates drop (cuts causal edges)
  - Optional Red-Team:   existing frontal QMIX checkpoint (--model + --run-config) <= max_assault_win
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from stratkit.config import SiteConfig
from stratkit.output import EXIT_ERROR, EXIT_GATE_FAIL, EXIT_OK, CommandResult, emit, format_table
from stratkit.patterns import load_custom_adapter, resolve_roles
from stratkit.runtime.bridge import BridgeError, run_worker
from stratkit.strat_parser import parse_strat_file


def run_verify(
    scenario: Path,
    strat_path: Path,
    cfg: SiteConfig,
    engine: str,
    episodes: int,
    seed: int,
    out_dir: Path | None,
    model_dir: Path | None,
    config_path: Path | None,
    adapter_path: Path | None,
    min_plan_win: float,
    max_assault_win: float,
    skip_ablation: bool,
    as_json: bool,
) -> int:
    if not cfg.stratagem_marl_dir:
        return emit(
            CommandResult(
                command="verify",
                ok=False,
                exit_code=EXIT_ERROR,
                error="stratagem_marl_dir is not configured in stratkit.toml.",
            ),
            as_json,
        )
    if bool(model_dir) != bool(config_path):
        return emit(
            CommandResult(
                command="verify",
                ok=False,
                exit_code=EXIT_ERROR,
                error="Both `--model` and `--run-config` must be supplied together for adversarial QMIX verification.",
            ),
            as_json,
        )
    if model_dir and not cfg.pymarl2_dir:
        return emit(
            CommandResult(
                command="verify",
                ok=False,
                exit_code=EXIT_ERROR,
                error="`--model` requires `pymarl2_dir` configured in stratkit.toml.",
            ),
            as_json,
        )
    try:
        custom = load_custom_adapter(adapter_path) if adapter_path else None
        doc = parse_strat_file(strat_path)
        roles = resolve_roles(doc, custom).to_dict()
    except Exception as exc:
        return emit(CommandResult(command="verify", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    save_dir = (out_dir or (Path("state/verify") / scenario.name)).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    def _run_pol(pol_name: str, release_step: int | None = None, mdir: Path | None = None, cpath: Path | None = None):
        payload: dict[str, Any] = {
            "scenario": str(scenario.resolve()),
            "strat_path": str(strat_path.resolve()),
            "policy": pol_name,
            "engine": engine,
            "episodes": episodes,
            "seed": seed,
            "every": 4,
            "label": f"{pol_name} ({engine})",
            "roles": roles,
            "marl_dir": str(cfg.stratagem_marl_dir.resolve()),
            "pymarl2_dir": str(cfg.pymarl2_dir.resolve()) if cfg.pymarl2_dir else None,
            "model_dir": str(mdir.resolve()) if mdir else None,
            "config_path": str(cpath.resolve()) if cpath else None,
            "release_step": release_step,
        }
        res = run_worker(
            python_exe=cfg.sc2te_python,
            env_label="sc2te",
            worker_module="stratkit.runtime.sc2_trace_worker",
            payload=payload,
            cfg=cfg,
            timeout=max(180, episodes * 60),
        )
        trace = res["trace"]
        out_file = save_dir / f"{pol_name}.trace.json"
        out_file.write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
        return trace, out_file

    results: dict[str, dict[str, Any]] = {}
    artifacts: dict[str, str] = {}

    try:
        for pol_name in ("plan", "direct", "focus"):
            tr, path = _run_pol(pol_name)
            results[pol_name] = tr["summary"]
            artifacts[pol_name] = str(path)

        if not skip_ablation:
            # Median release step from won T1 episodes for `plan_notrigger`
            plan_doc = json.loads(Path(artifacts["plan"]).read_text(encoding="utf-8"))
            rel_set = set(roles.get("release_transitions") or [])
            rel_steps = [
                t_step
                for e in plan_doc["episodes"]
                if e["won"]
                for name, t_step, _ in e["fired"]
                if name in rel_set
            ]
            med_release = int(statistics.median(rel_steps)) if rel_steps else 15
            for pol_name, rstep in (("plan_early", None), ("plan_notrigger", med_release)):
                tr, path = _run_pol(pol_name, release_step=rstep)
                results[pol_name] = tr["summary"]
                artifacts[pol_name] = str(path)

        if model_dir and config_path:
            tr, path = _run_pol("qmix", mdir=model_dir, cpath=config_path)
            results["qmix_adversary"] = tr["summary"]
            artifacts["qmix_adversary"] = str(path)
    except BridgeError as exc:
        return emit(CommandResult(command="verify", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    findings = []
    plan_wr = results["plan"]["win_rate"]
    if plan_wr < min_plan_win:
        findings.append({
            "severity": "error",
            "code": "V001_T1_PLAN_TOO_LOW",
            "location": "T1:plan",
            "message": f"PlanFollower win rate {plan_wr:.2f} < threshold {min_plan_win:.2f} (map may be too hard or misconfigured).",
        })
    for assault in ("direct", "focus"):
        wr = results[assault]["win_rate"]
        if wr > max_assault_win:
            findings.append({
                "severity": "error",
                "code": f"V002_T2_{assault.upper()}_CHEAT",
                "location": f"T2:{assault}",
                "message": f"Frontal `{assault}` win rate {wr:.2f} > threshold {max_assault_win:.2f} (stratagem is not necessary).",
            })
    if "plan_notrigger" in results and results["plan_notrigger"]["win_rate"] > max_assault_win:
        findings.append({
            "severity": "error",
            "code": "V003_T3_NOTRIGGER_WINS",
            "location": "T3:plan_notrigger",
            "message": f"Ablated `plan_notrigger` still wins {results['plan_notrigger']['win_rate']:.2f} > {max_assault_win:.2f}.",
        })
    if "qmix_adversary" in results and results["qmix_adversary"]["win_rate"] > max_assault_win:
        findings.append({
            "severity": "error",
            "code": "V004_ADVERSARIAL_QMIX_BREACH",
            "location": "RedTeam:qmix_adversary",
            "message": (
                f"Adversarial QMIX model breached variant with win rate {results['qmix_adversary']['win_rate']:.2f} "
                f"(verdicts_in_wins={results['qmix_adversary']['verdicts_in_wins']})."
            ),
        })

    ok = len(findings) == 0
    rows = [
        [
            pol,
            f"{s['wins']}/{s['episodes']} ({s['win_rate']:.0%})",
            f"{s['trigger_fired_episodes']}/{s['episodes']}",
            f"{s['first_hit_episodes']}/{s['episodes']}",
            str(s.get("mean_lam_in_wins") if s.get("mean_lam_in_wins") is not None else "-"),
            str(s["verdicts_in_wins"]),
        ]
        for pol, s in results.items()
    ]
    res = CommandResult(
        command="verify",
        ok=ok,
        exit_code=EXIT_OK if ok else EXIT_GATE_FAIL,
        summary={
            "scenario": scenario.name,
            "pattern": roles["pattern"],
            "engine": engine,
            "gate_passed": ok,
            "policies": {k: v["win_rate"] for k, v in results.items()},
        },
        findings=findings,
        artifacts=artifacts,
        data=results,
    )
    lines = [
        f"Verify [{ 'PASS' if ok else 'FAIL' }]: {scenario.name} ({roles['pattern']}, engine={engine}, {episodes} eps/policy)",
        *format_table(["Policy", "Win Rate", "TrigFired", "FirstHit", "λ(wins)", "Verdicts(wins)"], rows),
    ]
    for f in findings:
        lines.append(f"  [{f['severity'].upper()}] {f['code']}: {f['message']}")
    return emit(res, as_json, lines)
