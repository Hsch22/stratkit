"""Site configuration and dual-venv (strat-rl / sc2te) resolution.

Zero third-party dependencies: parses stratkit.toml via stdlib `tomllib` (3.11+)
or a strict minimal section/string TOML reader on Python 3.10.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _parse_toml_minimal(text: str) -> dict[str, Any]:
    """Strict minimal TOML subset parser (tables + string/int/bool values) for Python 3.10."""
    root: dict[str, Any] = {}
    cur = root
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # Strip inline comment outside double/single quotes
        quote_ch: str | None = None
        escaped = False
        cleaned_chars = []
        for ch in line:
            if quote_ch == '"':
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    quote_ch = None
            elif quote_ch == "'":
                if ch == "'":
                    quote_ch = None
            else:
                if ch in ('"', "'"):
                    quote_ch = ch
                elif ch == "#":
                    break
            cleaned_chars.append(ch)
        line = "".join(cleaned_chars).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = line[1:-1].strip()
            cur = root
            for part in sec.split("."):
                cur = cur.setdefault(part.strip(), {})
            continue
        if "=" not in line:
            raise ValueError(f"Invalid TOML syntax at line {lineno}: {raw}")
        k, v = line.split("=", 1)
        key = k.strip().strip('"')
        val_s = v.strip()
        if val_s.startswith('"') and val_s.endswith('"') and len(val_s) >= 2:
            val: Any = re.sub(r'\\(["\\])', r"\1", val_s[1:-1])
        elif val_s.startswith("'") and val_s.endswith("'") and len(val_s) >= 2:
            val = val_s[1:-1]
        elif val_s in ("true", "false"):
            val = val_s == "true"
        elif re.fullmatch(r"-?\d+", val_s):
            val = int(val_s)
        else:
            raise ValueError(f"Unsupported TOML value at line {lineno}: {val_s}")
        cur[key] = val
    return root


def load_toml(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]
        return tomllib.loads(raw)
    except ModuleNotFoundError:
        return _parse_toml_minimal(raw)


@dataclass
class SiteConfig:
    config_path: Path | None = None
    code_root: Path | None = None
    stratagem_dsl_dir: Path | None = None
    stratagem_marl_dir: Path | None = None
    pymarl2_dir: Path | None = None
    sc2_path: Path | None = None
    stormlib_path: Path | None = None
    strat_rl_python: Path | None = None
    strat_cli: Path | None = None
    sc2te_python: Path | None = None
    host: str = ""
    gpus: str = ""
    gpu_reservations_dir: Path | None = None
    swanlab_project: str = ""
    archive_dir: Path | None = None
    map_aliases: dict[str, str] = field(default_factory=dict)

    def to_summary(self) -> dict[str, Any]:
        def _s(p: Path | None) -> str | None:
            return str(p) if p else None

        return {
            "config_path": _s(self.config_path),
            "code_root": _s(self.code_root),
            "stratagem_dsl_dir": _s(self.stratagem_dsl_dir),
            "stratagem_marl_dir": _s(self.stratagem_marl_dir),
            "pymarl2_dir": _s(self.pymarl2_dir),
            "sc2_path": _s(self.sc2_path),
            "stormlib_path": _s(self.stormlib_path),
            "strat_rl_python": _s(self.strat_rl_python),
            "strat_cli": _s(self.strat_cli),
            "sc2te_python": _s(self.sc2te_python),
            "host": self.host,
            "gpus": self.gpus,
            "gpu_reservations_dir": _s(self.gpu_reservations_dir),
            "swanlab_project": self.swanlab_project,
            "archive_dir": _s(self.archive_dir),
            "map_aliases_count": len(self.map_aliases),
        }


def _find_config_file(explicit: str | Path | None = None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Config file not found: {p}")
        return p
    env_p = os.environ.get("STRATKIT_CONFIG")
    if env_p:
        p = Path(env_p).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"STRATKIT_CONFIG points to missing file: {p}")
        return p
    cwd = Path.cwd().resolve()
    for parent in [cwd, *cwd.parents]:
        cand = parent / "stratkit.toml"
        if cand.is_file():
            return cand
    return None


def _opt_path(val: str | None, resolve_symlinks: bool = True, base_dir: Path | None = None) -> Path | None:
    if not val:
        return None
    expanded = os.path.expanduser(val)
    p = Path(expanded)
    if base_dir is not None and not p.is_absolute():
        p = base_dir / p
    return p.resolve() if resolve_symlinks else Path(os.path.abspath(str(p)))


def _env_or_toml_path(
    env_var: str,
    toml_val: str | None,
    cfg_dir: Path | None,
    resolve_symlinks: bool = True,
) -> Path | None:
    ev = os.environ.get(env_var)
    if ev:
        return _opt_path(ev, resolve_symlinks=resolve_symlinks)
    return _opt_path(toml_val, resolve_symlinks=resolve_symlinks, base_dir=cfg_dir)


def _first_existing(*candidates: Path | None) -> Path | None:
    for c in candidates:
        if c and c.exists():
            return c
    return None


def load_site_config(explicit: str | Path | None = None) -> SiteConfig:
    cfg_path = _find_config_file(explicit)
    data = load_toml(cfg_path) if cfg_path else {}
    paths = data.get("paths", {})
    envs = data.get("envs", {})
    cluster = data.get("cluster", {})
    maps = data.get("maps", {})

    cfg_dir = cfg_path.parent if cfg_path else None
    code_root = _env_or_toml_path("STRATKIT_CODE_ROOT", paths.get("code_root"), cfg_dir)
    if code_root is None and cfg_path is not None:
        # Check if sibling repos live next to config file
        parent = cfg_path.parent
        if (parent / "StratagemDSL-RL").is_dir():
            code_root = parent

    envs_root = _opt_path(os.environ.get("RLC_ENVS")) or (code_root / "envs" if code_root else None)

    dsl_dir = _env_or_toml_path("STRATKIT_DSL_DIR", paths.get("stratagem_dsl_dir"), cfg_dir) or _first_existing(
        code_root / "StratagemDSL-RL" if code_root else None,
        Path.cwd() / "StratagemDSL-RL",
    )
    marl_dir = _env_or_toml_path("STRATKIT_MARL_DIR", paths.get("stratagem_marl_dir"), cfg_dir) or _first_existing(
        code_root / "StratagemDSL-MARL" if code_root else None,
        Path.cwd() / "StratagemDSL-MARL",
    )
    pymarl2_dir = _env_or_toml_path("STRATKIT_PYMARL2_DIR", paths.get("pymarl2_dir"), cfg_dir) or _first_existing(
        code_root / "pymarl2" if code_root else None,
        Path.cwd() / "pymarl2",
    )
    sc2_path = _env_or_toml_path("SC2PATH", paths.get("sc2_path"), cfg_dir) or _first_existing(
        envs_root / "StarCraftII" if envs_root else None,
    )
    stormlib_path = _env_or_toml_path("STORMLIB_PATH", paths.get("stormlib_path"), cfg_dir)

    strat_rl_python = _env_or_toml_path(
        "STRATKIT_STRAT_RL_PYTHON", envs.get("strat_rl_python"), cfg_dir, resolve_symlinks=False
    ) or _first_existing(
        envs_root / "strat-rl" / "bin" / "python" if envs_root else None,
    )
    if strat_rl_python is None:
        # Check if current python already has stratagemdsl importable
        try:
            import stratagemdsl  # type: ignore[import-not-found] # noqa: F401
            strat_rl_python = Path(sys.executable)
        except ImportError:
            pass

    strat_cli = _env_or_toml_path(
        "STRATKIT_STRAT_CLI", envs.get("strat_cli"), cfg_dir, resolve_symlinks=False
    ) or _first_existing(
        envs_root / "strat-rl" / "bin" / "strat" if envs_root else None,
        _opt_path(shutil.which("strat"), resolve_symlinks=False),
    )
    sc2te_python = _env_or_toml_path(
        "STRATKIT_SC2TE_PYTHON", envs.get("sc2te_python"), cfg_dir, resolve_symlinks=False
    ) or _first_existing(
        envs_root / "sc2te" / "bin" / "python" if envs_root else None,
    )
    if sc2te_python is None:
        try:
            import smac  # type: ignore[import-not-found] # noqa: F401
            sc2te_python = Path(sys.executable)
        except ImportError:
            pass

    return SiteConfig(
        config_path=cfg_path,
        code_root=code_root,
        stratagem_dsl_dir=dsl_dir,
        stratagem_marl_dir=marl_dir,
        pymarl2_dir=pymarl2_dir,
        sc2_path=sc2_path,
        stormlib_path=stormlib_path,
        strat_rl_python=strat_rl_python,
        strat_cli=strat_cli,
        sc2te_python=sc2te_python,
        host=os.environ.get("RLC_HOST") or cluster.get("host", ""),
        gpus=os.environ.get("RLC_GPUS") or cluster.get("gpus", ""),
        gpu_reservations_dir=_env_or_toml_path("GPU_RESERVATIONS", cluster.get("gpu_reservations_dir"), cfg_dir),
        swanlab_project=os.environ.get("SWANLAB_PROJECT") or cluster.get("swanlab_project", ""),
        archive_dir=_env_or_toml_path("RLC_ARCHIVE", cluster.get("archive_dir"), cfg_dir),
        map_aliases={str(k): str(v) for k, v in maps.items()},
    )
