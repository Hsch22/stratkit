"""`stratkit doctor`, `stratkit init`, and `stratkit agent-guide` commands."""
from __future__ import annotations

import importlib.resources
import shutil
import sys
from pathlib import Path

from stratkit import __version__
from stratkit.config import SiteConfig
from stratkit.output import EXIT_GATE_FAIL, EXIT_OK, CommandResult, emit, format_table
from stratkit.patterns import BUILTIN_ADAPTERS

EXAMPLE_TOML_TEMPLATE = """# stratkit site configuration (keep machine-specific paths out of git / submissions)

[paths]
code_root = ""
stratagem_dsl_dir = ""
stratagem_marl_dir = ""
pymarl2_dir = ""
sc2_path = ""
stormlib_path = ""

[envs]
strat_rl_python = ""
strat_cli = ""
sc2te_python = ""

[cluster]
host = ""
gpus = ""
gpu_reservations_dir = ""
swanlab_project = ""
archive_dir = ""

[maps]
# Optional canonical short names:
# dhls_v1s_summit_siege = "summit"
"""


def run_init(target: Path, force: bool, as_json: bool) -> int:
    dst = target.resolve()
    if dst.exists() and not force:
        res = CommandResult(
            command="init",
            ok=False,
            exit_code=EXIT_GATE_FAIL,
            error=f"{dst} already exists (pass --force to overwrite)",
        )
        return emit(res, as_json)
    dst.write_text(EXAMPLE_TOML_TEMPLATE, encoding="utf-8")
    res = CommandResult(
        command="init",
        ok=True,
        exit_code=EXIT_OK,
        summary={"created": str(dst)},
        artifacts={"config": str(dst)},
    )
    return emit(res, as_json, [f"Created {dst}", "Fill in `[paths]` / `[envs]` and run `stratkit doctor`."])


def run_doctor(cfg: SiteConfig, as_json: bool) -> int:
    checks = [
        ("python", sys.executable, True, f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"),
        ("stratkit.toml", str(cfg.config_path or "-"), cfg.config_path is not None, "optional (env vars also work)"),
        ("StratagemDSL-RL", str(cfg.stratagem_dsl_dir or "-"), bool(cfg.stratagem_dsl_dir and cfg.stratagem_dsl_dir.is_dir()), "needed for audit --full / map probe --fix-version"),
        ("StratagemDSL-MARL", str(cfg.stratagem_marl_dir or "-"), bool(cfg.stratagem_marl_dir and cfg.stratagem_marl_dir.is_dir()), "needed for audit --full / trace / verify"),
        ("pymarl2", str(cfg.pymarl2_dir or "-"), bool(cfg.pymarl2_dir and cfg.pymarl2_dir.is_dir()), "needed for exp run / qmix trace"),
        ("strat-rl python", str(cfg.strat_rl_python or "-"), bool(cfg.strat_rl_python and cfg.strat_rl_python.exists()), "needed for fuzz / MPQ inspect"),
        ("strat CLI", str(cfg.strat_cli or "-"), bool(cfg.strat_cli and cfg.strat_cli.exists()), "needed for audit --full"),
        ("sc2te python", str(cfg.sc2te_python or "-"), bool(cfg.sc2te_python and cfg.sc2te_python.exists()), "needed for map probe / map check / trace / verify"),
        ("SC2PATH", str(cfg.sc2_path or "-"), bool(cfg.sc2_path and cfg.sc2_path.is_dir()), "needed for real SC2 engine"),
        ("xelatex", shutil.which("xelatex") or "-", shutil.which("xelatex") is not None, "optional: release --check-latex"),
    ]
    offline_ready = True
    runtime_ready = bool(cfg.sc2te_python and cfg.sc2_path and cfg.stratagem_marl_dir)
    dsl_ready = bool(cfg.strat_rl_python and cfg.strat_cli and cfg.stratagem_dsl_dir)

    rows = [[name, "OK" if ok else "MISSING", val, note] for name, val, ok, note in checks]
    findings = [
        {"severity": "info", "location": name, "message": f"{'OK' if ok else 'MISSING'} ({val}) — {note}"}
        for name, val, ok, note in checks
    ]
    res = CommandResult(
        command="doctor",
        ok=True,
        exit_code=EXIT_OK,
        summary={
            "version": __version__,
            "offline_commands_ready": offline_ready,
            "dsl_bridge_ready": dsl_ready,
            "sc2_runtime_ready": runtime_ready,
            "builtin_patterns": sorted(BUILTIN_ADAPTERS.keys()),
        },
        findings=findings,
        data=cfg.to_summary(),
    )
    lines = [
        f"stratkit {__version__} environment check",
        *format_table(["Component", "Status", "Path", "Role"], rows),
        "",
        f"Offline commands (audit/cf/exp diag/render/release): READY",
        f"DSL compiler bridge (audit --full/fuzz/map --fix):   {'READY' if dsl_ready else 'NOT CONFIGURED'}",
        f"SC2 MARL runtime (map/trace/verify/exp run):         {'READY' if runtime_ready else 'NOT CONFIGURED'}",
        f"Built-in stratagem adapters ({len(BUILTIN_ADAPTERS)}): {', '.join(sorted(BUILTIN_ADAPTERS))}",
    ]
    return emit(res, as_json, lines)


def run_agent_guide(as_json: bool) -> int:
    text: str | None = None
    try:
        pkg_skill = importlib.resources.files("stratkit").joinpath("SKILL.md")
        if pkg_skill.is_file():
            text = pkg_skill.read_text(encoding="utf-8")
    except Exception:
        text = None
    if text is None:
        repo_skill = Path(__file__).resolve().parents[3] / "SKILL.md"
        if repo_skill.is_file():
            text = repo_skill.read_text(encoding="utf-8")
    if text is None:
        text = (
            "# stratkit Agent Guide\n\n"
            "Run every command with `--json` for structured output (exit 0=pass, 1=gate fail, 2=error).\n"
            "Workflow: `map probe` -> `map check` -> `audit` -> `cf` -> `verify` -> `trace` -> `exp run/diag` -> `render` -> `release`.\n"
        )
    if as_json:
        res = CommandResult(command="agent-guide", ok=True, summary={"length": len(text)}, data={"markdown": text})
        return emit(res, True)
    print(text)
    return EXIT_OK
