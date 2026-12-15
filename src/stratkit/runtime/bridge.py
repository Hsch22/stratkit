"""Subprocess bridge to transparently execute workers inside strat-rl (Py3.12) or sc2te (Py3.10).

Passes structured JSON over stdin/stdout so the top-level `stratkit` CLI stays
zero-dependency and works from any Python >= 3.10 interpreter.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from stratkit.config import SiteConfig

SRC_ROOT = Path(__file__).resolve().parents[2]  # .../src


class BridgeError(RuntimeError):
    pass


def _build_env(cfg: SiteConfig, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    parts = [str(SRC_ROOT)]
    if cfg.stratagem_dsl_dir:
        dsl_src = cfg.stratagem_dsl_dir / "src"
        if dsl_src.is_dir():
            parts.append(str(dsl_src))
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if cfg.sc2_path:
        env["SC2PATH"] = str(cfg.sc2_path)
    if cfg.stormlib_path:
        env["STORMLIB_PATH"] = str(cfg.stormlib_path)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    if extra_env:
        env.update(extra_env)
    return env


def run_worker(
    python_exe: Path | None,
    env_label: str,
    worker_module: str,
    payload: dict[str, Any],
    cfg: SiteConfig,
    cwd: Path | None = None,
    timeout: int = 600,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    if python_exe is None or not python_exe.exists():
        raise BridgeError(
            f"Required `{env_label}` Python environment is not configured or missing. "
            f"Configure `[envs]` in stratkit.toml (run `stratkit init`) or set STRATKIT_CODE_ROOT."
        )
    cmd = [str(python_exe), "-m", worker_module]
    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            cwd=str(cwd) if cwd else None,
            env=_build_env(cfg, extra_env),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise BridgeError(f"Worker `{worker_module}` timed out after {timeout}s.") from exc
    except OSError as exc:
        raise BridgeError(f"Failed to launch `{env_label}` worker `{worker_module}` ({python_exe}): {exc}") from exc
    stdout = proc.stdout.strip()
    # Workers emit a single JSON object on the last non-empty line prefixed with STRATKIT_JSON:
    marker = "STRATKIT_JSON:"
    json_line = None
    for line in reversed(stdout.splitlines()):
        if line.startswith(marker):
            json_line = line[len(marker) :]
            break
    if json_line is None:
        if proc.returncode != 0:
            raise BridgeError(
                f"Worker `{worker_module}` failed (exit {proc.returncode}):\n"
                f"{(proc.stderr or proc.stdout).strip()[-1500:]}"
            )
        raise BridgeError(f"Worker `{worker_module}` produced no JSON marker. Raw stdout:\n{stdout[-800:]}")
    try:
        result = json.loads(json_line)
    except json.JSONDecodeError as exc:
        raise BridgeError(f"Invalid JSON from worker `{worker_module}`: {exc}") from exc
    if not result.get("worker_ok", True) or proc.returncode != 0:
        raise BridgeError(result.get("error") or f"Worker `{worker_module}` failed (exit {proc.returncode})")
    return result
