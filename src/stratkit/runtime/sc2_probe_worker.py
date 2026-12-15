"""Worker running inside `sc2te` (Python 3.10 with pysc2 / numpy / scipy).

Handles:
  - action="probe_maps":  test loading .SC2Map files in isolated SC2 subprocesses
  - action="pathing":     read real SC2 game_info.start_raw.pathing_grid & check ground positions
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MARKER = "STRATKIT_JSON:"

PROBE_CHILD = r'''
import json, sys
from absl import flags
flags.FLAGS(["probe"])
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc_pb, common_pb2
path = sys.argv[1]
rc = run_configs.get()
with rc.start(want_rgb=False) as c:
    create = sc_pb.RequestCreateGame(local_map=sc_pb.LocalMap(map_path=path, map_data=rc.map_data(path)))
    create.player_setup.add(type=sc_pb.Participant)
    create.player_setup.add(type=sc_pb.Computer, race=common_pb2.Random, difficulty=sc_pb.VeryEasy)
    c.create_game(create)
    c.join_game(sc_pb.RequestJoinGame(race=common_pb2.Terran, options=sc_pb.InterfaceOptions(raw=True)))
    gi = c.game_info()
    w = gi.start_raw.map_size.x
    h = gi.start_raw.map_size.y
    c.step(16)
    obs = c.observe()
    print("OK_PROBE_JSON:" + json.dumps({"units": len(obs.observation.raw_data.units), "size": f"{w}x{h}", "name": gi.map_name}, ensure_ascii=False), flush=True)
'''


def _probe_one(path: str, timeout: float) -> dict[str, Any]:
    t0 = time.time()
    abs_p = os.path.abspath(path)
    try:
        p = subprocess.run(
            [sys.executable, "-c", PROBE_CHILD, abs_p],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        combined = p.stdout + "\n" + p.stderr
        ok = p.returncode == 0 and "OK_PROBE_JSON:" in p.stdout
        reason = ""
        meta: dict[str, Any] = {}
        if ok:
            line = next(l for l in p.stdout.splitlines() if "OK_PROBE_JSON:" in l)
            meta = json.loads(line.split("OK_PROBE_JSON:", 1)[1])
        else:
            if "Error signal: '11'" in combined:
                reason = "SC2 crashed (signal 11)"
            else:
                lines = [l for l in combined.strip().splitlines() if l.strip()]
                reason = (lines[-1] if lines else "no output")[:200]
    except subprocess.TimeoutExpired:
        ok, reason, meta = False, f"timeout {timeout}s", {}
    return {
        "map": os.path.basename(abs_p),
        "path": abs_p,
        "loads": ok,
        "seconds": round(time.time() - t0, 1),
        "reason": reason,
        **meta,
    }


def _probe_maps(payload: dict[str, Any]) -> dict[str, Any]:
    maps = payload["maps"]
    jobs = int(payload.get("jobs", 2))
    timeout = float(payload.get("timeout", 120))
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        rows = list(pool.map(lambda m: _probe_one(m, timeout), maps))
    return {"worker_ok": True, "maps": rows}


def _pathing_check(payload: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    from absl import flags
    from scipy import ndimage

    flags.FLAGS(["stratkit_pathing"])
    from pysc2 import run_configs
    from s2clientprotocol import common_pb2, sc2api_pb2 as sc_pb

    base_map = str(Path(payload["base_map"]).resolve())
    positions = payload["positions"]  # list of {name, x, y, kind, air_only}
    want_ascii = bool(payload.get("ascii", False))
    ascii_step = max(1, int(payload.get("ascii_step", 2)))

    rc = run_configs.get()
    with rc.start(want_rgb=False) as c:
        create = sc_pb.RequestCreateGame(local_map=sc_pb.LocalMap(map_path=base_map, map_data=rc.map_data(base_map)))
        create.player_setup.add(type=sc_pb.Participant)
        create.player_setup.add(type=sc_pb.Computer, race=common_pb2.Random, difficulty=sc_pb.VeryEasy)
        c.create_game(create)
        c.join_game(sc_pb.RequestJoinGame(race=common_pb2.Terran, options=sc_pb.InterfaceOptions(raw=True)))
        gi = c.game_info()
        g = gi.start_raw.pathing_grid

    w, h = g.size.x, g.size.y
    grid = np.unpackbits(np.frombuffer(g.data, dtype=np.uint8))[: w * h].reshape(h, w).astype(bool)
    labels, n_comp = ndimage.label(grid)
    sizes = [int(s) for s in ndimage.sum(grid, labels, range(1, n_comp + 1))]
    top_sizes = sorted(sizes, reverse=True)[:5]

    ys_all, xs_all = np.nonzero(grid)
    checked = []
    ground_comps: dict[int, list[str]] = {}
    issues = []

    for pos in positions:
        name = pos["name"]
        x, y = float(pos["x"]), float(pos["y"])
        air_only = bool(pos.get("air_only", False))
        kind = pos.get("kind", "unknown")
        xi, yi = math.floor(x), math.floor(y)
        in_bounds = 0 <= yi < h and 0 <= xi < w
        pathable = bool(in_bounds and grid[yi, xi])
        comp = int(labels[yi, xi]) if pathable else 0

        nearest = None
        if not pathable and len(xs_all) > 0:
            k = int(np.argmin((xs_all + 0.5 - x) ** 2 + (ys_all + 0.5 - y) ** 2))
            nearest = [float(xs_all[k] + 0.5), float(ys_all[k] + 0.5)]

        status = "ok"
        domain = pos.get("domain") or ("AIR" if air_only else "GND")
        if not in_bounds:
            status = "out_of_bounds"
            issues.append({
                "severity": "error",
                "location": name,
                "message": f"{kind} `{name}` at ({x}, {y}) is out of map bounds ({w}x{h})",
            })
        elif air_only:
            status = "region_ok" if domain == "REG" else "air_ok"
        elif not pathable:
            status = "blocked"
            issues.append({
                "severity": "error",
                "location": name,
                "message": f"{kind} `{name}` at ({x}, {y}) is NOT ground-pathable; nearest pathable cell is {nearest}",
            })
        else:
            ground_comps.setdefault(comp, []).append(name)

        checked.append({
            "name": name,
            "kind": kind,
            "x": x,
            "y": y,
            "domain": domain,
            "air_only": air_only,
            "in_bounds": in_bounds,
            "pathable": pathable,
            "component": comp,
            "nearest_pathable": nearest,
            "status": status,
        })

    # Verify all ground entities share one connected component
    main_comp = max(ground_comps, key=lambda cid: len(ground_comps[cid]), default=0)
    for cid, names in sorted(ground_comps.items()):
        if cid != main_comp:
            issues.append({
                "severity": "error",
                "location": ",".join(names),
                "message": f"Ground positions {names} are in disconnected component {cid} (main component is {main_comp})",
            })

    ascii_rows = None
    if want_ascii:
        # Downsample cleanly for compact Agent reading
        markers: dict[tuple[int, int], str] = {}
        for idx, pos in enumerate(checked):
            gx, gy = int(pos["x"]) // ascii_step, int(pos["y"]) // ascii_step
            markers[(gx, gy)] = chr(ord("A") + (idx % 26))
        ascii_rows = []
        for y in range(h - 1, -1, -ascii_step):
            row_chars = []
            for x in range(0, w, ascii_step):
                mk = markers.get((x // ascii_step, y // ascii_step))
                if mk:
                    row_chars.append(mk)
                else:
                    sub = grid[max(0, y - ascii_step + 1) : y + 1, x : min(w, x + ascii_step)]
                    row_chars.append("." if sub.any() else "#")
            ascii_rows.append(f"{y:3d} " + "".join(row_chars))

    return {
        "worker_ok": True,
        "base_map": os.path.basename(base_map),
        "width": w,
        "height": h,
        "pathable_cells": int(grid.sum()),
        "components": n_comp,
        "largest_components": top_sizes,
        "main_ground_component": main_comp,
        "positions": checked,
        "issues": issues,
        "ascii_grid": ascii_rows,
    }


def main() -> int:
    payload = json.loads(sys.stdin.read())
    action = payload["action"]
    try:
        if action == "probe_maps":
            res = _probe_maps(payload)
        elif action == "pathing":
            res = _pathing_check(payload)
        else:
            raise ValueError(f"Unknown sc2_probe_worker action: {action}")
        print(MARKER + json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(MARKER + json.dumps({"worker_ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
