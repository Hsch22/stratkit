"""`stratkit exp`: Declarative experiment check/run, learning-curve diagnosis, and early-stop gate."""
from __future__ import annotations

import getpass
import json
import os
import re
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from stratkit.config import SiteConfig
from stratkit.output import EXIT_ERROR, EXIT_GATE_FAIL, EXIT_OK, CommandResult, emit, format_table

DIAG_FIELDS = [
    ("test_battle_won_mean", "T.win"),
    ("battle_won_mean", "tr.win"),
    ("test_return_mean", "T.ret"),
    ("return_mean", "tr.ret"),
    ("q_taken_mean", "q"),
    ("target_mean", "target"),
    ("td_error_abs", "td_err"),
    ("grad_norm", "gnorm"),
    ("ep_length_mean", "tr.len"),
]

CHECKPOINT_FILES = ("agent.th", "mixer.th", "opt.th")


def parse_jobs_tsv(path: Path) -> list[dict[str, Any]]:
    jobs = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = raw.rstrip("\n").split("\t")
        if len(parts) < 2:
            raise ValueError(f"{path.name}:{lineno}: expected `<name>\\t<variant>[\\t<extras>]`, got: {raw!r}")
        name = parts[0].strip()
        variant = parts[1].strip()
        extras_str = parts[2].strip() if len(parts) >= 3 else ""
        extras = extras_str.split() if extras_str else []
        jobs.append({"line": lineno, "name": name, "variant": variant, "extras": extras})
    return jobs


def derive_canonical_name(
    variant: str,
    extras: list[str],
    defaults: dict[str, Any],
    map_aliases: dict[str, str],
) -> str:
    kv: dict[str, str] = {}
    for tok in extras:
        if "=" not in tok:
            raise ValueError(f"Malformed extra argument (expected key=value): {tok!r}")
        k, v = tok.split("=", 1)
        kv[k.strip()] = v.strip()

    map_tok = map_aliases.get(variant, variant)

    obs = kv.get("env_args.obs_plan_phase", "").lower() == "true" or kv.get("env_args.state_plan_phase", "").lower() == "true"
    rphase = float(kv.get("env_args.reward_phase", "0") or 0)
    rmode = kv.get("env_args.reward_phase_mode", "bonus")
    sig_parts = []
    if obs:
        sig_parts.append("obs")
    if rphase > 0:
        sig_parts.append("potential" if rmode == "potential" else "bonus")
    sig = "-".join(sig_parts) if sig_parts else "none"
    if kv.get("env_args.plan_infer_attacked", "").lower() == "false" and sig != "none":
        sig += "-oldtracker"

    t_max = int(kv.get("t_max", defaults.get("t_max", 2050000)))
    t_tok = f"t{t_max // 1000}k"

    mods = []
    buf = int(kv.get("buffer_size", defaults.get("buffer_size", 500)))
    if buf != int(defaults.get("buffer_size", 500)):
        mods.append(f"buf{buf}")
    bs = int(kv.get("batch_size", defaults.get("batch_size", 64)))
    if bs != int(defaults.get("batch_size", 64)):
        mods.append(f"bs{bs}")
    if "lr_anneal_end" in kv and kv["lr_anneal_end"].lower() not in ("null", "none"):
        mods.append("lranneal")
    if "reset_interval" in kv and kv["reset_interval"].lower() not in ("null", "none", "0"):
        mods.append(f"reset{int(kv['reset_interval']) // 1000}k")
    if "env_args.episode_limit" in kv:
        mods.append(f"limit{kv['env_args.episode_limit']}")
    if "env_args.step_mul" in kv:
        mods.append(f"sm{kv['env_args.step_mul']}")
    if kv.get("env_args.reward_only_positive", "").lower() == "false":
        mods.append("negrew")

    seed_tok = f"s{kv['seed']}" if "seed" in kv else "srand"
    pieces = [map_tok, sig, t_tok, *mods, seed_tok]
    return "_".join(pieces)


def run_exp_check(
    jobs_path: Path,
    cfg: SiteConfig,
    t_max: int,
    buffer_size: int,
    batch_size: int,
    strict_names: bool,
    as_json: bool,
) -> int:
    try:
        jobs = parse_jobs_tsv(jobs_path)
    except Exception as exc:
        return emit(CommandResult(command="exp check", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    defaults = {"t_max": t_max, "buffer_size": buffer_size, "batch_size": batch_size}
    findings = []
    seen_names: set[str] = set()
    rows = []

    for j in jobs:
        if j["name"] in seen_names:
            findings.append({
                "severity": "error",
                "code": "E001_DUPLICATE_JOB_NAME",
                "location": f"{jobs_path.name}:{j['line']}",
                "message": f"Duplicate job name `{j['name']}`.",
            })
        seen_names.add(j["name"])
        try:
            canon = derive_canonical_name(j["variant"], j["extras"], defaults, cfg.map_aliases)
        except Exception as exc:
            findings.append({
                "severity": "error",
                "code": "E002_BAD_EXTRAS",
                "location": f"{jobs_path.name}:{j['line']}",
                "message": str(exc),
            })
            canon = "?"
        match = j["name"] == canon
        if not match:
            findings.append({
                "severity": "error" if strict_names else "warn",
                "code": "E003_NON_CANONICAL_NAME",
                "location": f"{jobs_path.name}:{j['line']}",
                "message": f"Name `{j['name']}` does not match canonical config name `{canon}`.",
            })
        rows.append([j["line"], j["name"], canon, "OK" if match else "DIFF", j["variant"]])

    has_err = any(f["severity"] == "error" for f in findings)
    res = CommandResult(
        command="exp check",
        ok=not has_err,
        exit_code=EXIT_OK if not has_err else EXIT_GATE_FAIL,
        summary={"jobs": len(jobs), "errors": sum(1 for f in findings if f["severity"] == "error"), "warnings": sum(1 for f in findings if f["severity"] == "warn")},
        findings=findings,
        data=[{"line": r[0], "name": r[1], "canonical": r[2], "match": r[3] == "OK", "variant": r[4]} for r in rows],
    )
    lines = format_table(["Line", "Declared Name", "Canonical Name", "Match", "Variant"], rows)
    return emit(res, as_json, lines)


def parse_pymarl_log(path: Path) -> list[dict[str, Any]]:
    rows = []
    text = path.read_text(encoding="utf-8", errors="ignore")
    for blk in text.split("Recent Stats")[1:]:
        tm = re.search(r"t_env:\s*(\d+)", blk)
        if not tm:
            continue
        r: dict[str, Any] = {"t": int(tm.group(1))}
        for k in [k for k, _ in DIAG_FIELDS] + ["test_ep_length_mean"]:
            m = re.search(r"(?<![\w])" + k + r":\s*(-?[0-9.]+(?:e[+-]?\d+)?)", blk)
            if m:
                r[k] = float(m.group(1))
        rows.append(r)
    return rows


def _mean(xs: list[float]) -> float | None:
    return (sum(xs) / len(xs)) if xs else None


def run_exp_diag(
    run_specs: list[str],
    mode: str,
    window: int | None,
    as_json: bool,
) -> int:
    if window is not None and window <= 0:
        return emit(
            CommandResult(command="exp diag", ok=False, exit_code=EXIT_ERROR, error=f"--window must be > 0, got {window}"),
            as_json,
        )
    parsed: list[tuple[str, list[dict[str, Any]]]] = []
    used_labels: set[str] = set()
    for spec in run_specs:
        if "=" in spec:
            label, raw_path = spec.split("=", 1)
        else:
            raw_path = spec
            base_lbl = Path(raw_path).stem or raw_path
            label = base_lbl
            suffix = 2
            while label in used_labels:
                label = f"{base_lbl}#{suffix}"
                suffix += 1
        used_labels.add(label)
        p = Path(raw_path).expanduser().resolve()
        if not p.is_file():
            return emit(
                CommandResult(command="exp diag", ok=False, exit_code=EXIT_ERROR, error=f"Log file not found: {p}"),
                as_json,
            )
        parsed.append((label, parse_pymarl_log(p)))

    w = window or (100_000 if mode == "windows" else 200_000)
    data_out: dict[str, Any] = {}
    lines: list[str] = []

    if mode == "windows":
        top = max((r["t"] for _, rows in parsed for r in rows), default=0)
        headers = ["Window"] + [lbl for lbl, _ in parsed]
        tbl_rows = []
        per_run: dict[str, list[tuple[int, float]]] = {lbl: [] for lbl, _ in parsed}
        for lo in range(0, top + 1, w):
            cells = [f"{lo / 1e6:.2f}-{(lo + w) / 1e6:.2f}M"]
            any_val = False
            for lbl, rows in parsed:
                seg = [r for r in rows if lo <= r["t"] < lo + w and "test_battle_won_mean" in r]
                mw = _mean([r["test_battle_won_mean"] for r in seg])
                ml = _mean([r.get("test_ep_length_mean", 0.0) for r in seg])
                if mw is not None:
                    any_val = True
                    per_run[lbl].append((lo, mw))
                    cells.append(f"{mw:.2f} (len {ml:.0f})" if ml is not None else f"{mw:.2f}")
                else:
                    cells.append("-")
            if any_val:
                tbl_rows.append(cells)
        lines.extend(format_table(headers, tbl_rows))
        lines.append("")
        for lbl, rows in parsed:
            pts = [(r["t"], r["test_battle_won_mean"]) for r in rows if "test_battle_won_mean" in r]
            ws = per_run[lbl]
            if not pts or not ws:
                data_out[lbl] = {"status": "no_test_points"}
                continue
            best_pt = max(pts, key=lambda x: x[1])
            best_w = max(ws, key=lambda x: x[1])
            last_w = ws[-1]
            ratio = round(last_w[1] / best_w[1], 3) if best_w[1] > 0 else None
            # Classify trajectory health
            if best_w[1] < 0.15:
                diagnosis = "stuck_low (never learned)"
            elif ratio is not None and ratio >= 0.80:
                diagnosis = "stable (last/best >= 80%)"
            else:
                diagnosis = "collapsed_after_peak (last/best < 80%)"
            data_out[lbl] = {
                "best_point": {"t": best_pt[0], "win_rate": round(best_pt[1], 4)},
                "best_window": {"t_lo": best_w[0], "win_rate": round(best_w[1], 4)},
                "last_window": {"t_lo": last_w[0], "win_rate": round(last_w[1], 4)},
                "last_over_best": ratio,
                "diagnosis": diagnosis,
            }
            ratio_s = f"{ratio:.0%}" if ratio is not None else "-"
            lines.append(
                f"  {lbl}: best_pt={best_pt[1]:.2f}@{best_pt[0]/1e6:.2f}M | "
                f"best_win={best_w[1]:.2f}@{best_w[0]/1e6:.2f}M | last_win={last_w[1]:.2f} | "
                f"last/best={ratio_s} -> {diagnosis}"
            )
    else:
        for lbl, rows in parsed:
            top = max((r["t"] for r in rows), default=0)
            headers = ["Window"] + [short for _, short in DIAG_FIELDS]
            tbl_rows = []
            win_dicts = []
            for lo in range(0, top + 1, w):
                seg = [r for r in rows if lo <= r["t"] < lo + w]
                vals = [_mean([r[k] for r in seg if k in r]) for k, _ in DIAG_FIELDS]
                if any(v is not None for v in vals):
                    tbl_rows.append(
                        [f"{lo / 1e6:.2f}-{(lo + w) / 1e6:.2f}M"]
                        + [f"{v:.3f}" if v is not None else "-" for v in vals]
                    )
                    win_dicts.append({
                        "t_lo": lo,
                        **{short: (round(v, 4) if v is not None else None) for (_, short), v in zip(DIAG_FIELDS, vals)},
                    })
            data_out[lbl] = win_dicts
            lines.append(f"== {lbl}")
            lines.extend(format_table(headers, tbl_rows))

    res = CommandResult(
        command="exp diag",
        ok=True,
        exit_code=EXIT_OK,
        summary={"mode": mode, "window": w, "runs": len(parsed)},
        data=data_out,
    )
    return emit(res, as_json, lines)


def _gpu_pick(cands: list[int], res_dir: Path | None, my_res: Path) -> int | None:
    def _q(args: list[str]) -> list[str]:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, check=True).stdout.splitlines()

    uuid = {int(l.split(",")[0]): l.split(",")[1].strip() for l in _q(["--query-gpu=index,uuid", "--format=csv,noheader"]) if l.strip()}
    busy = {l.split(",")[0].strip() for l in _q(["--query-compute-apps=gpu_uuid", "--format=csv,noheader"]) if l.strip()}
    reserved: set[int] = set()
    if res_dir and res_dir.is_dir():
        for p in res_dir.glob("*.json"):
            if p.resolve() == my_res.resolve():
                continue
            try:
                reserved |= set(json.loads(p.read_text(encoding="utf-8")).get("gpus", []))
            except Exception:
                pass
    for g in cands:
        if g in uuid and uuid[g] not in busy and g not in reserved:
            return g
    return None


def _gpu_apps_count(card: int) -> int:
    u = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(card)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return sum(1 for a in apps if a.strip() == u)


def run_exp_run(
    jobs_path: Path,
    scenarios_dir: Path,
    out_dir: Path | None,
    gpu: str,
    cfg: SiteConfig,
    t_max: int,
    batch_run: int,
    buffer_size: int,
    batch_size: int,
    settle_sec: int,
    dry_run: bool,
    strict_names: bool,
    as_json: bool,
) -> int:
    if not (cfg.pymarl2_dir and cfg.sc2te_python):
        return emit(
            CommandResult(
                command="exp run",
                ok=False,
                exit_code=EXIT_ERROR,
                error="pymarl2_dir and sc2te_python must be configured in stratkit.toml.",
            ),
            as_json,
        )
    try:
        jobs = parse_jobs_tsv(jobs_path)
    except Exception as exc:
        return emit(CommandResult(command="exp run", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)
    if not jobs:
        return emit(CommandResult(command="exp run", ok=False, exit_code=EXIT_ERROR, error="No jobs found in TSV."), as_json)

    # Validate scenarios, duplicate names, and canonical names before acquiring GPU
    defaults = {"t_max": t_max, "buffer_size": buffer_size, "batch_size": batch_size}
    seen_names: set[str] = set()
    for j in jobs:
        if j["name"] in seen_names:
            return emit(
                CommandResult(
                    command="exp run",
                    ok=False,
                    exit_code=EXIT_GATE_FAIL,
                    error=f"Duplicate job name `{j['name']}` at line {j['line']} (would clobber logs/checkpoints).",
                ),
                as_json,
            )
        seen_names.add(j["name"])
        sc_path = scenarios_dir / j["variant"]
        if not sc_path.exists():
            return emit(
                CommandResult(command="exp run", ok=False, exit_code=EXIT_ERROR, error=f"Missing scenario dir: {sc_path}"),
                as_json,
            )
        if strict_names:
            try:
                canon = derive_canonical_name(j["variant"], j["extras"], defaults, cfg.map_aliases)
            except Exception as exc:
                return emit(
                    CommandResult(command="exp run", ok=False, exit_code=EXIT_ERROR, error=f"Job `{j['name']}`: {exc}"),
                    as_json,
                )
            if j["name"] != canon:
                return emit(
                    CommandResult(
                        command="exp run",
                        ok=False,
                        exit_code=EXIT_GATE_FAIL,
                        error=f"Job `{j['name']}` does not match canonical name `{canon}` (pass --no-strict-names to override).",
                    ),
                    as_json,
                )

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_out = (out_dir or Path(f"results/qmix-{stamp}")).resolve()
    run_out.mkdir(parents=True, exist_ok=True)
    (run_out / "jobs.tsv").write_text(jobs_path.read_text(encoding="utf-8"), encoding="utf-8")

    env = os.environ.copy()
    if cfg.sc2_path:
        env["SC2PATH"] = str(cfg.sc2_path)
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    if not dry_run and not (Path.home() / ".swanlab" / ".netrc").is_file():
        env["SWANLAB_MODE"] = "offline"

    def _job_with_args(j: dict[str, Any]) -> list[str]:
        has_tmax = any(x.startswith("t_max=") for x in j["extras"])
        args = [
            f"env_args.scenario={(scenarios_dir / j['variant']).resolve()}",
            f"name=qmix_{j['name']}",
            "runner=parallel",
            f"batch_size_run={batch_run}",
            f"buffer_size={buffer_size}",
            f"batch_size={batch_size}",
            "use_cuda=True",
            "save_model=True",
            "save_model_interval=500000",
            f"local_results_path={run_out}",
        ]
        if not has_tmax:
            args.append(f"t_max={t_max}")
        if cfg.swanlab_project:
            args.extend([
                "use_swanlab=True",
                f"swanlab_project={cfg.swanlab_project}",
                f"swanlab_name={j['name']}-{stamp}",
            ])
        args.extend(j["extras"])
        return args

    if dry_run:
        written = {}
        for j in jobs:
            cfg_out = run_out / f"{j['name']}.config.json"
            cmd = [
                str(cfg.sc2te_python),
                "src/main.py",
                "--config=qmix",
                "--env-config=sc2te_strat",
                "save_config",
                "with",
                *_job_with_args(j),
                f"config_filename={cfg_out}",
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(cfg.pymarl2_dir), env=env)
            if p.returncode != 0:
                return emit(
                    CommandResult(
                        command="exp run",
                        ok=False,
                        exit_code=EXIT_ERROR,
                        error=f"Dry-run failed for {j['name']}:\n{(p.stderr or p.stdout)[-1000:]}",
                    ),
                    as_json,
                )
            written[j["name"]] = str(cfg_out)
        res = CommandResult(
            command="exp run",
            ok=True,
            exit_code=EXIT_OK,
            summary={"dry_run": True, "jobs": len(jobs), "out_dir": str(run_out)},
            artifacts=written,
        )
        return emit(res, as_json, [f"DRY RUN OK ({len(jobs)} configs written to {run_out})"])

    # Real launch with GPU reservation & settle anti-race guard
    host = cfg.host or socket.gethostname().split(".")[0]
    res_dir = (cfg.gpu_reservations_dir / host) if cfg.gpu_reservations_dir else None
    res_file = (res_dir or run_out) / f"stratkit_qmix_{os.getpid()}.json"
    if gpu == "auto":
        cands = [int(x) for x in cfg.gpus.split()] if cfg.gpus else list(range(8))
        card = None
        while card is None:
            cand = _gpu_pick(cands, res_dir, res_file)
            if cand is None:
                time.sleep(5)
                continue
            res_file.parent.mkdir(parents=True, exist_ok=True)
            res_file.write_text(
                json.dumps({"gpus": [cand], "owner": f"{getpass.getuser()} stratkit ({run_out})", "pid": os.getpid(), "created_at": int(time.time())}),
                encoding="utf-8",
            )
            if settle_sec > 0:
                time.sleep(settle_sec)
            if _gpu_apps_count(cand) == 0:
                card = cand
            else:
                res_file.unlink(missing_ok=True)
    else:
        try:
            card = int(gpu)
        except ValueError:
            return emit(
                CommandResult(command="exp run", ok=False, exit_code=EXIT_ERROR, error=f"Invalid --gpu value {gpu!r} (expected integer or 'auto')."),
                as_json,
            )
        res_file.parent.mkdir(parents=True, exist_ok=True)
        res_file.write_text(
            json.dumps({"gpus": [card], "owner": f"{getpass.getuser()} stratkit ({run_out})", "pid": os.getpid(), "created_at": int(time.time())}),
            encoding="utf-8",
        )

    env["CUDA_VISIBLE_DEVICES"] = str(card)
    procs: list[tuple[str, subprocess.Popen[Any], Any]] = []
    try:
        for j in jobs:
            log_fh = open(run_out / f"{j['name']}.log", "w", encoding="utf-8")
            cmd = [
                str(cfg.sc2te_python),
                "src/main.py",
                "--config=qmix",
                "--env-config=sc2te_strat",
                "with",
                *_job_with_args(j),
            ]
            try:
                p = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, cwd=str(cfg.pymarl2_dir), env=env)
            except Exception:
                log_fh.close()
                raise
            procs.append((j["name"], p, log_fh))
        statuses = {}
        for name, p, log_fh in procs:
            rc = p.wait()
            log_fh.close()
            statuses[name] = rc
    finally:
        for _, _, log_fh in procs:
            if not log_fh.closed:
                log_fh.close()
        res_file.unlink(missing_ok=True)

    ok = all(rc == 0 for rc in statuses.values())
    res = CommandResult(
        command="exp run",
        ok=ok,
        exit_code=EXIT_OK if ok else EXIT_GATE_FAIL,
        summary={"gpu": card, "out_dir": str(run_out), "statuses": statuses},
        artifacts={"out_dir": str(run_out)},
    )
    return emit(res, as_json, [f"Completed on GPU {card} -> {run_out}: {statuses}"])


def _saved_checkpoint(run_dir: Path, name: str, step: int) -> int | None:
    done = []
    for d in run_dir.glob(f"models/qmix_{name}__*"):
        for p in d.iterdir():
            if (
                p.name.isdigit()
                and int(p.name) >= step
                and all((p / f).exists() for f in CHECKPOINT_FILES)
                and time.time() - max((p / f).stat().st_mtime for f in CHECKPOINT_FILES) > 30
            ):
                done.append(int(p.name))
    return min(done) if done else None


def _stop_linux_tree(name: str) -> tuple[int, int, int]:
    if not Path("/proc").is_dir():
        raise RuntimeError("Process tree termination requires Linux /proc; use --dry-run on macOS/Windows.")
    ps: dict[int, tuple[int, str]] = {}
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                st = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                ps[int(pid)] = (int(st[st.rfind(")") + 2 :].split()[1]), cmd)
            except OSError:
                continue
    kids: dict[int, list[int]] = {}
    for pid, (ppid, _) in ps.items():
        kids.setdefault(ppid, []).append(pid)
    key = f"name=qmix_{name} "
    tops = [p for p, (pp, c) in ps.items() if "src/main.py" in c and key in c + " " and key not in ps.get(pp, (0, ""))[1] + " "]
    tree, stack = [], list(tops)
    while stack:
        p = stack.pop()
        tree.append(p)
        stack.extend(kids.get(p, []))
    for p in tree:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(20)
    left = [p for p in tree if Path(f"/proc/{p}").exists()]
    for p in left:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return len(tops), len(tree), len(left)


def run_exp_gate(
    run_dir: Path,
    names: list[str],
    step: int,
    window: int,
    min_mean: float,
    min_peak: float,
    poll: int,
    dry_run: bool,
    as_json: bool,
) -> int:
    if not run_dir.is_dir():
        return emit(
            CommandResult(command="exp gate", ok=False, exit_code=EXIT_ERROR, error=f"Run directory not found: {run_dir}"),
            as_json,
        )
    decisions: dict[str, dict[str, Any]] = {}
    pending = list(names)

    while pending:
        for name in list(pending):
            log = run_dir / f"{name}.log"
            if not log.is_file():
                if dry_run:
                    decisions[name] = {"action": "missing_log"}
                    pending.remove(name)
                continue
            rows = parse_pymarl_log(log)
            pts = [(r["t"], r["test_battle_won_mean"]) for r in rows if "test_battle_won_mean" in r]
            ck = _saved_checkpoint(run_dir, name, step)
            if ck is None and dry_run:
                ck = max((t for t, _ in pts), default=0)
            if ck is None:
                if "Finished Training" in log.read_text(encoding="utf-8", errors="ignore"):
                    decisions[name] = {"action": "finished_before_step"}
                    pending.remove(name)
                continue
            ws = [w for t, w in pts if max(0, ck - window) <= t <= ck]
            if not ws:
                if dry_run:
                    decisions[name] = {"action": "no_tests_in_window", "at_step": ck}
                    pending.remove(name)
                continue
            mean_v, peak_v = sum(ws) / len(ws), max(ws)
            should_stop = mean_v < min_mean and peak_v < min_peak
            if should_stop and not dry_run:
                try:
                    n_top, n_tree, n_left = _stop_linux_tree(name)
                except RuntimeError as exc:
                    return emit(CommandResult(command="exp gate", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)
                action = "stopped"
                extra = {"procs_signaled": n_tree, "sigkill": n_left, "roots": n_top}
            elif should_stop:
                action = "would_stop"
                extra = {}
            else:
                action = "keep"
                extra = {}
            decisions[name] = {
                "action": action,
                "at_step": ck,
                "tests": len(ws),
                "mean": round(mean_v, 4),
                "peak": round(peak_v, 4),
                **extra,
            }
            pending.remove(name)
        if pending:
            if dry_run:
                break
            time.sleep(poll)

    res = CommandResult(
        command="exp gate",
        ok=True,
        exit_code=EXIT_OK,
        summary={"step": step, "window": window, "min_mean": min_mean, "min_peak": min_peak, "dry_run": dry_run},
        data=decisions,
    )
    rows = [
        [n, d.get("action"), d.get("at_step", "-"), d.get("mean", "-"), d.get("peak", "-")]
        for n, d in decisions.items()
    ]
    return emit(res, as_json, format_table(["Run", "Decision", "Step", "Mean", "Peak"], rows))
