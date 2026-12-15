"""`stratkit` CLI entrypoint.

All commands accept `--json` (before or after the subcommand) for machine-readable stdout
and return standardized exit codes: 0=PASS, 1=GATE FAIL, 2=ERROR.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stratkit import __version__
from stratkit.commands.audit import run_audit
from stratkit.commands.counterfactual import run_cf
from stratkit.commands.doctor import run_agent_guide, run_doctor, run_init
from stratkit.commands.exp import run_exp_check, run_exp_diag, run_exp_gate, run_exp_run
from stratkit.commands.fuzz import run_fuzz
from stratkit.commands.map_cmd import run_map_check, run_map_probe
from stratkit.commands.release import run_release
from stratkit.commands.render import run_render
from stratkit.commands.trace import run_trace_diagnose, run_trace_record
from stratkit.commands.verify import run_verify
from stratkit.config import load_site_config
from stratkit.output import EXIT_ERROR, CommandResult, emit


def _common_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--json", dest="as_json", action="store_true", default=argparse.SUPPRESS,
                   help="emit structured stratkit.result.v1 JSON on stdout")
    p.add_argument("--config", dest="config_path", type=Path, default=argparse.SUPPRESS,
                   help="path to stratkit.toml")
    return p


def build_parser() -> argparse.ArgumentParser:
    common = _common_parent()
    ap = argparse.ArgumentParser(
        prog="stratkit",
        description=(
            "Agent-friendly CLI workbench for StratagemDSL x StarCraft II x MARL.\n"
            "Supports all 5 built-in patterns (Lure, Feint, IndirectRelief, CovertBypass, Trap) + custom adapters.\n"
            "Exit codes: 0=pass, 1=gate failed, 2=error."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        parents=[common],
    )
    ap.add_argument("-V", "--version", action="version", version=f"stratkit {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # init / doctor / agent-guide
    p_init = sub.add_parser("init", parents=[common], help="create a starter stratkit.toml site config")
    p_init.add_argument("-o", "--output", type=Path, default=Path("stratkit.toml"))
    p_init.add_argument("--force", action="store_true")

    sub.add_parser("doctor", parents=[common], help="check local offline & SC2/DSL runtime environments")
    sub.add_parser("agent-guide", parents=[common], help="print concise Agent operating manual (SKILL.md)")

    # map {probe, check}
    p_map = sub.add_parser("map", parents=[common], help="SC2 map binary probe, t3Terrain fix, and real pathing_grid check")
    sub_map = p_map.add_subparsers(dest="map_cmd", required=True)

    p_mp = sub_map.add_parser("probe", parents=[common], help="probe .SC2Map loading in SC2 & inspect/fix t3Terrain.xml version")
    p_mp.add_argument("maps", nargs="+", type=Path)
    p_mp.add_argument("--jobs", type=int, default=2)
    p_mp.add_argument("--timeout", type=float, default=120.0)
    p_mp.add_argument("--terrain-version", action="store_true", help="also read t3Terrain.xml version via StormLib/MPQ")
    p_mp.add_argument("--fix-version", type=str, default=None, help="patch t3Terrain.xml version (e.g. 114) into copies under --out-dir")
    p_mp.add_argument("--out-dir", type=Path, default=None, help="output directory for patched maps")
    p_mp.add_argument("--skip-sc2", action="store_true", help="inspect/patch MPQ only without launching SC2")

    p_mc = sub_map.add_parser("check", parents=[common], help="check .strat coordinates against real SC2 pathing_grid (air/ground aware)")
    p_mc.add_argument("strat", type=Path)
    p_mc.add_argument("--base-map", type=Path, default=None)
    p_mc.add_argument("--ascii", dest="want_ascii", action="store_true", help="print compact Agent-friendly ASCII pathing grid")
    p_mc.add_argument("--ascii-step", type=int, default=2, help="downsampling stride for --ascii (default 2)")
    p_mc.add_argument("--include-regions", action="store_true", help="require region centers to be ground-pathable too")

    # audit
    p_aud = sub.add_parser("audit", parents=[common], help="cross-pattern static audit + optional 7-layer build")
    p_aud.add_argument("files", nargs="+", type=Path)
    p_aud.add_argument("--adapter", type=Path, default=None, help="custom pattern adapter (.json or .yaml)")
    p_aud.add_argument("--full", action="store_true", help="also execute upstream 7-layer build (strat + strat2sc2te)")
    p_aud.add_argument("-o", "--out-dir", type=Path, default=None, help="build output root for --full")
    p_aud.add_argument("--limit", type=int, default=None, help="episode step limit for layer 7 strat2sc2te")
    p_aud.add_argument("--strict", action="store_true", help="treat warnings as gate failures (exit 1)")

    # cf
    p_cf = sub.add_parser("cf", parents=[common], help="auto-generate pattern-aware counterfactual .strat map")
    p_cf.add_argument("strat", type=Path)
    p_cf.add_argument("-o", "--output", type=Path, default=None)
    p_cf.add_argument("--transition", action="append", dest="transitions", default=None,
                      help="explicit transition id(s) to disable (default: auto-resolved from intent.pattern)")
    p_cf.add_argument("--adapter", type=Path, default=None)
    p_cf.add_argument("--name", dest="strategy_name", type=str, default=None)

    # fuzz
    p_fz = sub.add_parser("fuzz", parents=[common], help="dual-frontend (Lark vs ANTLR) mutation + constructive F1-F3 red-team")
    p_fz.add_argument("files", nargs="*", type=Path, help="corpus .strat file(s); omit to run constructive F1-F3 probes only")
    p_fz.add_argument("-n", "--mutations", type=int, default=200)
    p_fz.add_argument("--seed", type=int, default=20261122)
    p_fz.add_argument("--no-constructive", action="store_true")
    p_fz.add_argument("--strict", action="store_true", help="fail gate on any lexer/constructive divergence")

    # trace {record, diagnose}
    p_tr = sub.add_parser("trace", parents=[common], help="record canonical stratkit.trace.v1 JSON & run causal funnel diagnosis")
    sub_tr = p_tr.add_subparsers(dest="trace_cmd", required=True)

    p_tr_rec = sub_tr.add_parser("record", parents=[common], help="roll out a policy on sc2/fake and record .trace.json")
    p_tr_rec.add_argument("scenario", type=Path, help="MARL scenario dir or .sc2te.json")
    p_tr_rec.add_argument("--strat", type=Path, required=True, help="source .strat file (for pattern roles & derives)")
    p_tr_rec.add_argument("--policy", choices=["plan", "direct", "focus", "random", "plan_notrigger", "plan_early", "qmix"], default="plan")
    p_tr_rec.add_argument("-o", "--output", type=Path, required=True)
    p_tr_rec.add_argument("--engine", choices=["sc2", "fake"], default="sc2")
    p_tr_rec.add_argument("--episodes", type=int, default=5)
    p_tr_rec.add_argument("--seed", type=int, default=0)
    p_tr_rec.add_argument("--every", type=int, default=2)
    p_tr_rec.add_argument("--label", type=str, default=None)
    p_tr_rec.add_argument("--model", type=Path, default=None)
    p_tr_rec.add_argument("--run-config", type=Path, default=None, help="PyMARL2 sacred config.json (for --policy qmix)")
    p_tr_rec.add_argument("--adapter", type=Path, default=None)
    p_tr_rec.add_argument("--release-step", type=int, default=None)
    p_tr_rec.add_argument("--limit", type=int, default=None)
    p_tr_rec.add_argument("--step-mul", type=int, default=None)
    p_tr_rec.add_argument("--no-monitor", action="store_true")

    p_tr_diag = sub_tr.add_parser("diagnose", parents=[common], help="compute 4-stage causal funnel & bottleneck from .trace.json")
    p_tr_diag.add_argument("traces", nargs="+", type=Path)

    # verify
    p_vf = sub.add_parser("verify", parents=[common], help="T1/T2/T3 causal verification + optional adversarial QMIX gate")
    p_vf.add_argument("scenario", type=Path)
    p_vf.add_argument("--strat", type=Path, required=True)
    p_vf.add_argument("--engine", choices=["sc2", "fake"], default="sc2")
    p_vf.add_argument("--episodes", type=int, default=10)
    p_vf.add_argument("--seed", type=int, default=1)
    p_vf.add_argument("-o", "--out-dir", type=Path, default=None)
    p_vf.add_argument("--model", type=Path, default=None, help="adversarial QMIX checkpoint dir")
    p_vf.add_argument("--run-config", type=Path, default=None, help="sacred config.json for --model")
    p_vf.add_argument("--adapter", type=Path, default=None)
    p_vf.add_argument("--min-plan-win", type=float, default=0.80)
    p_vf.add_argument("--max-assault-win", type=float, default=0.10)
    p_vf.add_argument("--skip-ablation", action="store_true")

    # exp {check, run, diag, gate}
    p_exp = sub.add_parser("exp", parents=[common], help="declarative experiment check/run, learning-curve diagnosis & early-stop gate")
    sub_exp = p_exp.add_subparsers(dest="exp_cmd", required=True)

    p_ec = sub_exp.add_parser("check", parents=[common], help="validate declarative jobs.tsv and canonical config names")
    p_ec.add_argument("jobs", type=Path)
    p_ec.add_argument("--t-max", type=int, default=2_050_000)
    p_ec.add_argument("--buffer", type=int, default=500)
    p_ec.add_argument("--batch", type=int, default=64)
    p_ec.add_argument("--strict-names", action="store_true")

    p_er = sub_exp.add_parser("run", parents=[common], help="launch jobs.tsv on PyMARL2 with GPU reservation & --dry-run support")
    p_er.add_argument("jobs", type=Path)
    p_er.add_argument("--scenarios-dir", type=Path, required=True)
    p_er.add_argument("-o", "--out-dir", type=Path, default=None)
    p_er.add_argument("--gpu", type=str, default="auto")
    p_er.add_argument("--t-max", type=int, default=2_050_000)
    p_er.add_argument("--batch-run", type=int, default=4)
    p_er.add_argument("--buffer", type=int, default=500)
    p_er.add_argument("--batch", type=int, default=64)
    p_er.add_argument("--settle", type=int, default=60)
    p_er.add_argument("--dry-run", action="store_true")
    p_er.add_argument("--no-strict-names", action="store_true")

    p_ed = sub_exp.add_parser("diag", parents=[common], help="diagnose PyMARL2 training logs (windows or TD/Q/grad breakdown)")
    p_ed.add_argument("runs", nargs="+", metavar="[LABEL=]LOG")
    p_ed.add_argument("--mode", choices=["windows", "diag"], default="windows")
    p_ed.add_argument("--window", type=int, default=None)

    p_eg = sub_exp.add_parser("gate", parents=[common], help="checkpoint early-stop gate for stagnant runs")
    p_eg.add_argument("run_dir", type=Path)
    p_eg.add_argument("names", nargs="+")
    p_eg.add_argument("--step", type=int, default=1_000_000)
    p_eg.add_argument("--window", type=int, default=100_000)
    p_eg.add_argument("--mean", type=float, default=0.10)
    p_eg.add_argument("--peak", type=float, default=0.25)
    p_eg.add_argument("--poll", type=int, default=60)
    p_eg.add_argument("--dry-run", action="store_true")

    # render
    p_ren = sub.add_parser("render", parents=[common], help="render .trace.json file(s) into offline interactive HTML playback")
    p_ren.add_argument("traces", nargs="+", type=Path)
    p_ren.add_argument("-o", "--output", type=Path, required=True)
    p_ren.add_argument("--title", type=str, default=None)
    p_ren.add_argument("--episode", type=int, default=-1, help="episode index to render (-1 = first won episode, else ep0)")

    # release
    p_rel = sub.add_parser("release", parents=[common], help="submission hygiene scan, optional XeLaTeX verify & UTF-8 zip builder")
    p_rel.add_argument("directory", type=Path)
    p_rel.add_argument("-o", "--output", type=Path, default=None, help="output .zip path (built only when 0 errors)")
    p_rel.add_argument("--forbid", action="append", default=[], help="extra forbidden regex pattern(s)")
    p_rel.add_argument("--check-latex", type=Path, default=None, help="optional main.tex to verify with 3-pass XeLaTeX")
    p_rel.add_argument("--ignore-junk", action="store_true", help="treat .DS_Store/__MACOSX as warnings (still excluded from zip)")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    ns = ap.parse_args(argv)
    as_json = bool(getattr(ns, "as_json", False))
    cfg_path = getattr(ns, "config_path", None)

    try:
        cfg = load_site_config(cfg_path)
    except Exception as exc:
        return emit(CommandResult(command=ns.cmd, ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    try:
        return _dispatch(ns, cfg, as_json)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        return emit(
            CommandResult(command=str(ns.cmd), ok=False, exit_code=EXIT_ERROR, error=f"{type(exc).__name__}: {exc}"),
            as_json,
        )


def _dispatch(ns: argparse.Namespace, cfg, as_json: bool) -> int:
    if ns.cmd == "init":
        return run_init(ns.output, ns.force, as_json)
    if ns.cmd == "doctor":
        return run_doctor(cfg, as_json)
    if ns.cmd == "agent-guide":
        return run_agent_guide(as_json)
    if ns.cmd == "map":
        if ns.map_cmd == "probe":
            return run_map_probe(
                ns.maps, cfg, ns.jobs, ns.timeout, ns.terrain_version, ns.fix_version, ns.out_dir, ns.skip_sc2, as_json
            )
        if ns.map_cmd == "check":
            return run_map_check(
                ns.strat, ns.base_map, cfg, ns.want_ascii, ns.ascii_step, ns.include_regions, as_json
            )
    if ns.cmd == "audit":
        return run_audit(ns.files, cfg, ns.adapter, ns.full, ns.out_dir, ns.limit, ns.strict, as_json)
    if ns.cmd == "cf":
        return run_cf(ns.strat, ns.output, ns.transitions, ns.adapter, ns.strategy_name, as_json)
    if ns.cmd == "fuzz":
        return run_fuzz(ns.files, cfg, ns.mutations, ns.seed, not ns.no_constructive, ns.strict, as_json)
    if ns.cmd == "trace":
        if ns.trace_cmd == "record":
            return run_trace_record(
                ns.scenario, ns.strat, ns.policy, ns.output, cfg, ns.engine, ns.episodes, ns.seed, ns.every,
                ns.label, ns.model, ns.run_config, ns.adapter, ns.release_step, ns.limit, ns.step_mul,
                ns.no_monitor, as_json,
            )
        if ns.trace_cmd == "diagnose":
            return run_trace_diagnose(ns.traces, as_json)
    if ns.cmd == "verify":
        return run_verify(
            ns.scenario, ns.strat, cfg, ns.engine, ns.episodes, ns.seed, ns.out_dir, ns.model,
            ns.run_config, ns.adapter, ns.min_plan_win, ns.max_assault_win, ns.skip_ablation, as_json,
        )
    if ns.cmd == "exp":
        if ns.exp_cmd == "check":
            return run_exp_check(ns.jobs, cfg, ns.t_max, ns.buffer, ns.batch, ns.strict_names, as_json)
        if ns.exp_cmd == "run":
            return run_exp_run(
                ns.jobs, ns.scenarios_dir, ns.out_dir, ns.gpu, cfg, ns.t_max, ns.batch_run,
                ns.buffer, ns.batch, ns.settle, ns.dry_run, not ns.no_strict_names, as_json,
            )
        if ns.exp_cmd == "diag":
            return run_exp_diag(ns.runs, ns.mode, ns.window, as_json)
        if ns.exp_cmd == "gate":
            return run_exp_gate(ns.run_dir, ns.names, ns.step, ns.window, ns.mean, ns.peak, ns.poll, ns.dry_run, as_json)
    if ns.cmd == "render":
        return run_render(ns.traces, ns.output, ns.title, ns.episode, as_json)
    if ns.cmd == "release":
        return run_release(ns.directory, ns.output, ns.forbid, ns.check_latex, ns.ignore_junk, as_json)

    return emit(CommandResult(command=str(ns.cmd), ok=False, exit_code=EXIT_ERROR, error="Unknown command"), as_json)


if __name__ == "__main__":
    raise SystemExit(main())
