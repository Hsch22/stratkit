"""`stratkit map probe` and `stratkit map check`: SC2 binary & real pathing_grid perception."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from stratkit.config import SiteConfig
from stratkit.output import EXIT_ERROR, EXIT_GATE_FAIL, EXIT_OK, CommandResult, emit, format_table
from stratkit.runtime.bridge import BridgeError, run_worker
from stratkit.strat_parser import parse_strat_file


def run_map_probe(
    maps: list[Path],
    cfg: SiteConfig,
    jobs: int,
    timeout: float,
    inspect_terrain: bool,
    fix_version: str | None,
    out_dir: Path | None,
    skip_sc2: bool,
    as_json: bool,
) -> int:
    map_paths = [p.resolve() for p in maps]
    missing = [str(p) for p in map_paths if not p.is_file()]
    if missing:
        return emit(
            CommandResult(command="map probe", ok=False, exit_code=EXIT_ERROR, error=f"Map file(s) not found: {missing}"),
            as_json,
        )
    map_strs = [str(p) for p in map_paths]
    probe_rows: dict[str, dict[str, Any]] = {
        m: {"map": Path(m).name, "path": m} for m in map_strs
    }
    # Map patched dst path -> original key when --fix-version is used
    dst_to_key: dict[str, str] = {}

    # Optional StormLib / MPQ terrain version inspection or patching
    if inspect_terrain or fix_version:
        try:
            if fix_version:
                if out_dir is None:
                    raise ValueError("--fix-version requires --out-dir <DIR> (never modifies originals in place).")
                mpq_res = run_worker(
                    python_exe=cfg.strat_rl_python,
                    env_label="strat-rl",
                    worker_module="stratkit.runtime.dsl_worker",
                    payload={
                        "action": "mpq_fix",
                        "maps": map_strs,
                        "target_version": fix_version,
                        "out_dir": str(out_dir.resolve()),
                    },
                    cfg=cfg,
                    cwd=cfg.stratagem_dsl_dir,
                )
                for row in mpq_res["maps"]:
                    key = row.get("src") or row["map"]
                    probe_rows[key].update({
                        "before_version": row["before_version"],
                        "terrain_version": row["after_version"],
                        "patched": row["patched"],
                        "patched_path": row["dst"],
                        "mpq_error": row["error"],
                    })
                    if not row["error"] and row.get("dst"):
                        dst_to_key[row["dst"]] = key
                # Probe the patched maps in SC2 if SC2 probing is enabled
                map_strs = [row["dst"] for row in mpq_res["maps"] if not row["error"]]
            else:
                mpq_res = run_worker(
                    python_exe=cfg.strat_rl_python,
                    env_label="strat-rl",
                    worker_module="stratkit.runtime.dsl_worker",
                    payload={"action": "mpq_inspect", "maps": map_strs},
                    cfg=cfg,
                    cwd=cfg.stratagem_dsl_dir,
                )
                for row in mpq_res["maps"]:
                    key = row.get("path") or row["map"]
                    probe_rows[key].update({
                        "terrain_version": row["terrain_version"],
                        "mpq_error": row["error"],
                    })
        except (BridgeError, ValueError) as exc:
            return emit(CommandResult(command="map probe", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    # Real SC2 load probe
    if not skip_sc2 and map_strs:
        try:
            sc2_res = run_worker(
                python_exe=cfg.sc2te_python,
                env_label="sc2te",
                worker_module="stratkit.runtime.sc2_probe_worker",
                payload={"action": "probe_maps", "maps": map_strs, "jobs": jobs, "timeout": timeout},
                cfg=cfg,
                timeout=int(timeout * max(1, len(map_strs) // max(1, jobs) + 1) + 60),
            )
        except BridgeError as exc:
            return emit(CommandResult(command="map probe", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)
        for row in sc2_res["maps"]:
            key = dst_to_key.get(row.get("path", ""), row.get("path", ""))
            if key in probe_rows:
                probe_rows[key].update(row)

    rows_list = list(probe_rows.values())
    findings = []
    for r in rows_list:
        if r.get("mpq_error"):
            findings.append({"severity": "error", "location": r["map"], "message": f"MPQ error: {r['mpq_error']}"})
        if not skip_sc2 and not r.get("loads", False):
            tv = r.get("terrain_version")
            hint = " (t3Terrain.xml version=115 is incompatible with Linux SC2 4.10; try `--fix-version 114 --out-dir ...`)" if tv == "115" else ""
            findings.append({
                "severity": "error",
                "location": r["map"],
                "message": f"Failed to load in SC2: {r.get('reason', 'unknown')}{hint}",
            })

    ok = len(findings) == 0
    loaded = sum(1 for r in rows_list if r.get("loads")) if not skip_sc2 else None
    res = CommandResult(
        command="map probe",
        ok=ok,
        exit_code=EXIT_OK if ok else EXIT_GATE_FAIL,
        summary={"total": len(rows_list), "loaded": loaded, "failures": len(findings)},
        findings=findings,
        data=rows_list,
    )
    table_rows = [
        [
            r["map"],
            "-" if skip_sc2 else ("OK" if r.get("loads") else "FAIL"),
            r.get("terrain_version") or "-",
            f"{r['seconds']}s" if "seconds" in r else "-",
            r.get("size") or "-",
            r.get("reason") or r.get("mpq_error") or ("patched" if r.get("patched") else ""),
        ]
        for r in rows_list
    ]
    lines = format_table(["Map", "SC2", "t3Terrain", "Time", "Size", "Note"], table_rows)
    return emit(res, as_json, lines)


def run_map_check(
    strat_path: Path,
    base_map: Path | None,
    cfg: SiteConfig,
    want_ascii: bool,
    ascii_step: int,
    include_regions: bool,
    as_json: bool,
) -> int:
    try:
        doc = parse_strat_file(strat_path)
    except Exception as exc:
        return emit(CommandResult(command="map check", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    resolved_base = base_map
    if resolved_base is None:
        if doc.base_map_rel and cfg.stratagem_dsl_dir:
            resolved_base = cfg.stratagem_dsl_dir / doc.base_map_rel
        else:
            return emit(
                CommandResult(
                    command="map check",
                    ok=False,
                    exit_code=EXIT_ERROR,
                    error="Could not resolve base map; pass --base-map <MAP.SC2Map> or configure stratagem_dsl_dir.",
                ),
                as_json,
            )

    if not resolved_base.is_file():
        return emit(
            CommandResult(
                command="map check",
                ok=False,
                exit_code=EXIT_ERROR,
                error=f"Base map not found: {resolved_base}",
            ),
            as_json,
        )

    positions = []
    for name, b in doc.bindings.items():
        if b.point is None:
            continue
        is_region = b.kind in ("circle", "rect")
        is_air = (not include_regions) if is_region else b.is_air_only
        domain = "REG" if is_region else ("AIR" if b.is_air_only else "GND")
        positions.append({
            "name": name,
            "kind": b.kind,
            "x": b.point[0],
            "y": b.point[1],
            "domain": domain,
            "air_only": is_air,
        })

    try:
        data = run_worker(
            python_exe=cfg.sc2te_python,
            env_label="sc2te",
            worker_module="stratkit.runtime.sc2_probe_worker",
            payload={
                "action": "pathing",
                "base_map": str(resolved_base.resolve()),
                "positions": positions,
                "ascii": want_ascii,
                "ascii_step": ascii_step,
            },
            cfg=cfg,
            timeout=120,
        )
    except BridgeError as exc:
        return emit(CommandResult(command="map check", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    issues = data["issues"]
    ok = len(issues) == 0
    res = CommandResult(
        command="map check",
        ok=ok,
        exit_code=EXIT_OK if ok else EXIT_GATE_FAIL,
        summary={
            "strat": strat_path.name,
            "base_map": data["base_map"],
            "size": f"{data['width']}x{data['height']}",
            "pathable_cells": data["pathable_cells"],
            "components": data["components"],
            "checked_positions": len(data["positions"]),
            "issues": len(issues),
        },
        findings=issues,
        data=data,
    )
    table_rows = [
        [
            p["name"],
            p["kind"],
            f"({p['x']}, {p['y']})",
            p.get("domain") or ("AIR" if p["air_only"] else "GND"),
            p["status"],
            p["component"],
            str(p["nearest_pathable"] or "-"),
        ]
        for p in data["positions"]
    ]
    lines = [
        f"Pathing check: {strat_path.name} on {data['base_map']} ({data['width']}x{data['height']}, "
        f"{data['pathable_cells']} pathable cells, {data['components']} components)",
        *format_table(["Entity", "Kind", "Point", "Domain", "Status", "Comp", "Nearest"], table_rows),
    ]
    if want_ascii and data.get("ascii_grid"):
        lines.append("")
        lines.append("Compact pathing grid ('.' pathable, '#' blocked, A/B/... entities):")
        legend = ", ".join(f"{chr(ord('A') + i % 26)}={p['name']}" for i, p in enumerate(data["positions"]))
        lines.append(f"  Legend: {legend}")
        lines.extend(data["ascii_grid"])
    return emit(res, as_json, lines)
