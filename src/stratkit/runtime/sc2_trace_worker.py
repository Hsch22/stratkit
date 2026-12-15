"""Worker running inside `sc2te` (Python 3.10 with StratagemTacticsEnv / PyMARL2).

Records canonical `stratkit.trace.v1` JSON across ANY StratagemDSL pattern
(Lure, Feint, IndirectRelief, CovertBypass, Trap, custom) on either `sc2` or `fake` engine.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

MARKER = "STRATKIT_JSON:"
TRACE_SCHEMA_VERSION = "stratkit.trace.v1"
POST_RADIUS = 10.0
DECAY_STEPS = 3
HIT_TOL = 0.002


def _load_plan_follower(marl_dir: Path):
    pf_path = marl_dir / "examples" / "plan_follower.py"
    if not pf_path.is_file():
        raise FileNotFoundError(f"PlanFollower not found at {pf_path}")
    spec = importlib.util.spec_from_file_location("plan_follower", pf_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PlanFollower


class RandomPolicy:
    def __init__(self, env, seed: int):
        import numpy as np

        self.env = env
        self.rng = np.random.default_rng(seed)

    def act(self):
        import numpy as np

        return [int(self.rng.choice(np.nonzero(a)[0])) for a in self.env.get_avail_actions()]


class DirectPolicy:
    def __init__(self, env, target: str):
        names = env.get_action_names()
        self.env = env
        self.target = names.index(f"attack_force:{target}") if f"attack_force:{target}" in names else 1
        self.attacks = [i for i, n in enumerate(names) if n.startswith("attack:")]

    def act(self):
        out = []
        for avail in self.env.get_avail_actions():
            if avail[0]:
                out.append(0)
            elif avail[self.target]:
                out.append(self.target)
            else:
                out.append(next((i for i in self.attacks if avail[i]), 1))
        return out


class FocusPolicy:
    """Frontal focus-fire assault on nearest enemy combat force, primary target last."""

    def __init__(self, env, target: str):
        names = env.get_action_names()
        self.env = env
        self.target = names.index(f"attack_force:{target}") if f"attack_force:{target}" in names else 1
        spec = env.spec
        self.guards = [f.name for f in spec.forces if f.side == "enemy" and f.kind != "asset"]
        self.guard_act = {g: names.index(f"attack_force:{g}") for g in self.guards if f"attack_force:{g}" in names}
        self.attack = {i: int(n.split("_")[-1]) for i, n in enumerate(names) if n.startswith("attack:enemy_")}

    def _hp(self, k: int) -> float:
        u = self.env.enemies.get(k)
        return (u.health + u.shield) if u is not None else float("inf")

    def act(self):
        tr = self.env.tracker
        alive = [g for g in self.guard_act if tr.members(g)]
        out = []
        for a_id, avail in enumerate(self.env.get_avail_actions()):
            if avail[0]:
                out.append(0)
                continue
            shots = [i for i in self.attack if avail[i]]
            if shots:
                out.append(min(shots, key=lambda i: self._hp(self.attack[i])))
                continue
            unit = self.env.agents.get(a_id)
            if alive and unit is not None:
                g = min(
                    alive,
                    key=lambda gname: (
                        math.hypot(tr.centroid(gname)[0] - unit.pos.x, tr.centroid(gname)[1] - unit.pos.y)
                        if tr.centroid(gname)
                        else 1e9
                    ),
                )
                if avail[self.guard_act[g]]:
                    out.append(self.guard_act[g])
                    continue
            out.append(self.target if avail[self.target] else 1)
        return out


class AblatedPlanPolicy:
    """PlanFollower with one causal edge cut: `plan_notrigger` or `plan_early`."""

    def __init__(self, env, roles_info: dict[str, Any], mode: str, release_step: int | None, PlanFollower):
        self.env = env
        self.roles = roles_info
        self.mode = mode
        self.release_step = release_step or 1
        self.plan = PlanFollower(env)
        self.direct = DirectPolicy(env, roles_info["primary_target"])
        forces = [sl.force for sl in env.tracker.slots("agent")]
        stim_set = set(roles_info["stimulus_actors"])
        exp_set = set(roles_info["exploit_forces"])
        self.is_stim = [f in stim_set for f in forces]
        self.is_exploit = [f in exp_set for f in forces]
        self.triggers = set(roles_info["trigger_transitions"])
        self.t = 0
        self.triggered = False

    def act(self):
        p, d, avail = self.plan.act(), self.direct.act(), self.env.get_avail_actions()
        self.t += 1
        fired = self.env.last_detail.get("plan_fired") or []
        self.triggered = self.triggered or any(n in self.triggers for n in fired)
        go = (self.t > self.release_step) if self.mode == "plan_notrigger" else self.triggered
        out = []
        for i, a in enumerate(p):
            if avail[i][0]:
                out.append(0)
            elif self.mode == "plan_notrigger" and self.is_stim[i]:
                out.append(1 if avail[i][1] else a)
            elif self.is_exploit[i] and go:
                out.append(d[i])
            else:
                out.append(a)
        return out


class QmixPolicy:
    def __init__(self, env, model_dir: Path, config: dict[str, Any], pymarl2_dir: Path):
        sys.path.insert(0, str(pymarl2_dir / "src"))
        import torch as th

        th.set_num_threads(1)
        from components.episode_buffer import EpisodeBatch
        from components.transforms import OneHot
        from controllers import REGISTRY as mac_registry

        args = SimpleNamespace(**config)
        args.use_cuda, args.device, args.batch_size_run = False, "cpu", 1
        info = env.get_env_info()
        args.n_agents, args.n_actions, args.state_shape = info["n_agents"], info["n_actions"], info["state_shape"]
        scheme = {
            "state": {"vshape": info["state_shape"]},
            "obs": {"vshape": info["obs_shape"], "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
            "avail_actions": {"vshape": (info["n_actions"],), "group": "agents", "dtype": th.int},
            "probs": {"vshape": (info["n_actions"],), "group": "agents", "dtype": th.float},
            "reward": {"vshape": (1,)},
            "terminated": {"vshape": (1,), "dtype": th.uint8},
        }
        groups = {"agents": args.n_agents}
        preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}
        self.new_batch = partial(
            EpisodeBatch, scheme, groups, 1, info["episode_limit"] + 1, preprocess=preprocess, device="cpu"
        )
        self.mac = mac_registry[args.mac](self.new_batch().scheme, groups, args)
        self.mac.load_models(str(model_dir))
        self.env = env
        self.reset()

    def reset(self):
        self.batch, self.t = self.new_batch(), 0
        self.mac.init_hidden(batch_size=1)

    def act(self):
        e = self.env
        self.batch.update(
            {"state": [e.get_state()], "avail_actions": [e.get_avail_actions()], "obs": [e.get_obs()]},
            ts=self.t,
        )
        actions = self.mac.select_actions(self.batch, t_ep=self.t, t_env=0, test_mode=True)
        self.batch.update({"actions": actions.cpu().numpy()}, ts=self.t)
        self.t += 1
        return [int(a) for a in actions[0].cpu().numpy()]


class _FullView:
    def __init__(self, world):
        self.w = world

    def __getattr__(self, k):
        return getattr(self.w, k)

    def count(self, name):
        c = self.w.count(name)
        return 0 if c is None and name in self.w.t.states else c

    def count_in(self, name, region):
        c = self.w.count_in(name, region)
        return 0 if c is None and name in self.w.t.states and region in self.w.sc.regions else c


def _intervals(series: list[bool]) -> list[list[int]]:
    out, start = [], None
    for i, v in enumerate(series + [False]):
        if v and start is None:
            start = i + 1
        elif not v and start is not None:
            out.append([start, i])
            start = None
    return out


class PatternMonitor:
    """Generic step-level causal monitor driven by the map's own `semantics { derive ... }`."""

    def __init__(self, strat_path: Path, env, roles_info: dict[str, Any]):
        from stratagemdsl.frontend import parse_source
        from stratagemdsl.net import build_net
        from stratagemdsl.play.worldguards import truth

        self.truth = truth
        self.derived = dict(build_net(parse_source(strat_path.read_text(encoding="utf-8"))).derived)
        self.roles = roles_info
        self.mapping = roles_info["derive_mapping"]  # {stimulus, shift, window} -> derive_name or None
        self.env = env
        self.guard = roles_info["primary_enemy_force"]
        self.names = list(self.derived.keys())
        self.reset()

    def reset(self):
        self.series: dict[str, list[bool]] = {n: [] for n in self.names}
        self.guard_counts: list[int] = []
        self.n0: int | None = None

    def step(self):
        pt = self.env.plan.pt
        marking, world = pt.game.marking_dict(pt.state), _FullView(pt.world)
        for n in self.names:
            self.series[n].append(bool(self.truth(self.derived[n], marking, self.derived, world)))
        if self.guard:
            c = world.count(self.guard) or 0
            self.guard_counts.append(c)
            if self.n0 is None:
                self.n0 = c

    def result(self, first_hit_t: int | None, guard_away_share: float | None) -> dict[str, Any]:
        first = {n: next((i + 1 for i, v in enumerate(sr) if v), None) for n, sr in self.series.items()}

        def _at(dname: str | None, t: int | None) -> bool:
            if not dname or not t or dname not in self.series or t > len(self.series[dname]):
                return False
            return bool(self.series[dname][t - 1])

        s_key = self.mapping.get("stimulus")
        r_key = self.mapping.get("shift")
        w_key = self.mapping.get("window")

        S = first.get(s_key) if s_key else None
        R = first.get(r_key) if r_key else None
        W = first.get(w_key) if w_key else None

        obls = self.roles.get("obligations") or ["O1", "O2", "O3"]
        c1 = (S is not None and R is not None and S <= R) if (s_key and r_key) else None
        c2 = (W is not None and R is not None and R <= W and _at(r_key, W)) if (r_key and w_key) else None
        c3 = (first_hit_t is not None and W is not None and W <= first_hit_t and _at(w_key, first_hit_t)) if w_key else None

        checks = [x for x in (c1, c2, c3) if x is not None]
        complete = (s_key is not None) and (r_key is not None) and (w_key is not None)
        conforms = all(checks) if checks else None

        lam = None
        if first_hit_t is not None and self.n0:
            alive_share = (self.guard_counts[first_hit_t - 1] or 0) / self.n0
            if r_key:
                lam = round(alive_share if _at(r_key, first_hit_t) else 0.0, 3)
            elif guard_away_share is not None:
                lam = round(guard_away_share, 3)

        strict = bool(conforms and lam is not None and lam >= 0.5) if conforms is not None else None

        named_obls: dict[str, Any] = {}
        vals = [c1, c2, c3]
        for idx, code in enumerate(obls[:3]):
            named_obls[code] = vals[idx]

        return {
            "complete_derives": complete,
            "derive_mapping": self.mapping,
            "first": first,
            "obligations": named_obls,
            "conforms": conforms,
            "strict": strict,
            "lam": lam,
            "intervals": {n: _intervals(sr) for n, sr in self.series.items()},
        }


def _durability(tr, name: str) -> float:
    m = tr.members(name)
    tot = sum(u.health_max + u.shield_max for u in m)
    return (sum(u.health + u.shield for u in m) / tot) if tot else 0.0


def _extract_terrain_snapshot(env) -> dict[str, Any] | None:
    try:
        # Works on both real SC2 (after reset) and FakeSC2 when terrain is present
        map_x = int(getattr(env, "map_x", 0) or 0)
        map_y = int(getattr(env, "map_y", 0) or 0)
        grid = None
        if hasattr(env, "_controller") and env._controller is not None:
            import numpy as np

            gi = env._controller.game_info()
            pg = gi.start_raw.pathing_grid
            w, h = pg.size.x, pg.size.y
            bits = np.unpackbits(np.frombuffer(pg.data, dtype=np.uint8))[: w * h].reshape(h, w).astype(int)
            map_x, map_y = w, h
            # Compact 2D int grid: 1 = pathable, 0 = blocked
            grid = bits.tolist()
        return {"width": map_x or 80, "height": map_y or 80, "grid": grid}
    except Exception:
        return None


def _judge_episode(ep: dict[str, Any], roles_info: dict[str, Any]) -> dict[str, Any]:
    triggers = set(roles_info["trigger_transitions"])
    trig_fired = [(n, t, s) for n, t, s in ep["fired"] if n in triggers]
    fh = ep["first_hit"]
    guard = roles_info["primary_enemy_force"]

    if fh is None:
        verdict = "no_hit"
    elif not guard or guard not in fh["guards"]:
        verdict = "stratagem_hit" if any(t <= fh["t"] for _, t, _ in trig_fired) else "direct_hit"
    else:
        trig_before = [x for x in trig_fired if x[1] <= fh["t"]]
        g = fh["guards"][guard]
        killed_at_post = sum(1 for d in ep["deaths"] if d["force"] == guard and d["t"] <= fh["t"] and d["at_post"])
        size = max(1, ep["sizes"].get(guard, 1))
        if not trig_before:
            verdict = "frontal"
        elif g["at_post"] < 0.3 and killed_at_post < 0.5 * size:
            verdict = "stratagem_raid" if g["dead"] < 0.7 else "trigger_then_kill"
        else:
            verdict = "trigger_then_kill" if g["dead"] >= 0.7 else "frontal"

    losses = {}
    cut = fh["t"] if fh else 10**9
    for gname in roles_info["enemy_forces"]:
        ds = [d for d in ep["deaths"] if d["force"] == gname]
        losses[gname] = {
            "before_post": sum(1 for d in ds if d["at_post"] and d["t"] <= cut),
            "before_away": sum(1 for d in ds if (not d["at_post"]) and d["t"] <= cut),
            "after": sum(1 for d in ds if d["t"] > cut),
            "size": ep["sizes"].get(gname, 0),
        }
    return {"verdict": verdict, "trigger_fired": trig_fired, "losses": losses}


def _run_trace(payload: dict[str, Any]) -> dict[str, Any]:
    from smac.env.sc2_tactics.stratagem import StratagemTacticsEnv

    scenario = Path(payload["scenario"]).resolve()
    policy_name = payload["policy"]
    episodes = int(payload.get("episodes", 5))
    seed = int(payload.get("seed", 0))
    every = max(1, int(payload.get("every", 2)))
    engine = payload.get("engine", "sc2")
    roles_info = payload["roles"]
    marl_dir = Path(payload["marl_dir"]).resolve()
    pymarl2_dir = Path(payload["pymarl2_dir"]).resolve() if payload.get("pymarl2_dir") else None
    strat_path = Path(payload["strat_path"]).resolve() if payload.get("strat_path") else None
    model_dir = Path(payload["model_dir"]).resolve() if payload.get("model_dir") else None
    config_path = Path(payload["config_path"]).resolve() if payload.get("config_path") else None
    release_step = payload.get("release_step")
    label = payload.get("label") or policy_name
    episode_limit = payload.get("episode_limit")
    step_mul = payload.get("step_mul")

    if scenario.is_dir():
        spec_matches = sorted(scenario.glob("*.sc2te.json"))
        if not spec_matches:
            raise FileNotFoundError(f"No *.sc2te.json found inside scenario directory: {scenario}")
        spec_path = spec_matches[0]
    else:
        if not scenario.is_file():
            raise FileNotFoundError(f"Scenario file not found: {scenario}")
        spec_path = scenario
    spec_json = json.loads(spec_path.read_text(encoding="utf-8"))
    spawns = {f["name"]: tuple(f["spawn"]) for f in spec_json["forces"]}
    regions = [
        {"name": r["name"], "x": r["center"][0], "y": r["center"][1], "r": r.get("radius", 5.0)}
        for r in spec_json.get("regions", [])
        if r.get("center")
    ]
    forces_meta = {
        f["name"]: {
            "side": f["side"],
            "kind": f["kind"],
            "role": f.get("role", ""),
            "count": f.get("count", 1),
            "spawn": f["spawn"],
        }
        for f in spec_json["forces"]
    }

    if policy_name == "qmix":
        if not (model_dir and config_path and pymarl2_dir):
            raise ValueError("qmix policy requires --model, --run-config, and pymarl2_dir configured.")
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        kwargs = dict(cfg["env_args"])
        kwargs.update(scenario=str(scenario), plan_tracking="on", seed=seed, engine=engine)
        if "reward_phase_mode" not in kwargs:
            kwargs["plan_infer_attacked"] = False
    else:
        cfg = None
        kwargs = dict(
            scenario=str(scenario),
            engine=engine,
            seed=seed,
            reward_tuple=False,
            info_detail=False,
            plan_tracking="on",
        )
    if episode_limit:
        kwargs["episode_limit"] = int(episode_limit)
    if step_mul:
        kwargs["step_mul"] = int(step_mul)

    env = StratagemTacticsEnv(**kwargs)
    PlanFollower = _load_plan_follower(marl_dir)
    monitor = None
    if strat_path and strat_path.is_file() and not payload.get("no_monitor", False):
        try:
            monitor = PatternMonitor(strat_path, env, roles_info)
        except ImportError:
            monitor = None  # stratagemdsl not installed inside sc2te

    target = roles_info.get("primary_target")
    if not target or target not in spawns:
        raise ValueError(
            f"Primary target {target!r} not found in scenario forces {sorted(spawns)}. "
            "Check intent.pattern bindings or supply --adapter."
        )
    sx, sy = spawns[target]
    mobile_forces = [f["name"] for f in spec_json["forces"] if f["kind"] != "asset"]
    asset_names = [f["name"] for f in spec_json["forces"] if f["kind"] == "asset"]

    terrain = None
    ep_records = []
    try:
        pol = None
        for ep_idx in range(episodes):
            env.reset()
            if terrain is None:
                terrain = _extract_terrain_snapshot(env)
            if policy_name == "qmix":
                pol = pol or QmixPolicy(env, model_dir, cfg, pymarl2_dir)
                pol.reset()
            elif policy_name == "plan":
                pol = PlanFollower(env)
            elif policy_name == "direct":
                pol = DirectPolicy(env, target)
            elif policy_name == "focus":
                pol = FocusPolicy(env, target)
            elif policy_name == "random":
                pol = RandomPolicy(env, seed * 100003 + ep_idx)
            elif policy_name in ("plan_notrigger", "plan_early"):
                pol = AblatedPlanPolicy(env, roles_info, policy_name, release_step, PlanFollower)
            else:
                raise ValueError(f"Unsupported policy: {policy_name}")

            tr = env.tracker
            init_counts = {k: v["slots"] for k, v in tr.summary().items()}
            act_names = env.get_action_names()
            agent_force = [s.force for s in tr.slots("agent")]

            frames, fired, deaths = [], [], []
            first_hit = None
            sh_prev = _durability(tr, target)
            decay = None
            total_ret = 0.0
            t, done = 0, False
            t0 = time.time()
            if monitor is not None:
                monitor.reset()

            while not done:
                acts = pol.act()
                r_step, done, _ = env.step(acts)
                total_ret += float(r_step)
                t += 1
                d = env.last_detail
                sec = round(tr.seconds(), 2)
                step_fired = list(d.get("plan_fired") or [])
                for name in step_fired:
                    fired.append((name, t, sec))
                for e in d.get("events", []):
                    if e["event"] == "died":
                        slot = tr.slots(e["group"])[e["slot"]]
                        pt = (round(slot.unit.pos.x, 1), round(slot.unit.pos.y, 1)) if slot.unit is not None else None
                        spawn_pt = spawns.get(e["force"])
                        deaths.append({
                            "force": e["force"],
                            "t": t,
                            "s": sec,
                            "pos": list(pt) if pt else None,
                            "at_post": (
                                pt is not None
                                and spawn_pt is not None
                                and math.hypot(pt[0] - spawn_pt[0], pt[1] - spawn_pt[1]) <= POST_RADIUS
                            ),
                        })
                if monitor is not None:
                    monitor.step()

                life = _durability(tr, target)
                drop, sh_prev = sh_prev - life, life
                if t <= DECAY_STEPS:
                    decay = drop if decay is None else min(decay, drop)
                snap = None
                if first_hit is None and drop > max(decay or 0.0, 0.0) + HIT_TOL:
                    snap = {}
                    for g in roles_info["enemy_forces"]:
                        if g not in spawns:
                            continue
                        gx, gy = spawns[g]
                        us = tr.members(g)
                        at_post = sum(1 for u in us if math.hypot(u.pos.x - gx, u.pos.y - gy) <= POST_RADIUS)
                        c = tr.centroid(g)
                        sz = max(1, init_counts.get(g, 1))
                        snap[g] = {
                            "dead": round(1 - len(us) / sz, 3),
                            "at_post": round(at_post / sz, 3),
                            "away": round((len(us) - at_post) / sz, 3),
                            "dist_to_target": round(math.hypot(c[0] - sx, c[1] - sy), 1) if c else None,
                        }
                    first_hit = {
                        "t": t,
                        "s": sec,
                        "guards": snap,
                        "exploit_alive": {
                            f: round(len(tr.members(f)) / max(1, init_counts.get(f, 1)), 3)
                            for f in roles_info["exploit_forces"]
                        },
                    }

                if t == 1 or t % every == 0 or done or snap is not None or step_fired:
                    f_frame = {}
                    for fn in mobile_forces:
                        ms = tr.members(fn)
                        c = tr.centroid(fn)
                        acts_f = Counter(act_names[a] for a, af in zip(acts, agent_force) if af == fn and a > 1)
                        f_frame[fn] = {
                            "n": len(ms),
                            "cx": round(c[0], 2) if c else None,
                            "cy": round(c[1], 2) if c else None,
                            "pts": [[round(u.pos.x, 1), round(u.pos.y, 1)] for u in ms],
                            "top_act": acts_f.most_common(1)[0][0] if acts_f else "",
                        }
                    a_frame = {}
                    for an in asset_names:
                        ms = tr.members(an)
                        pos = [round(ms[0].pos.x, 1), round(ms[0].pos.y, 1)] if ms else list(spawns[an])
                        a_frame[an] = {
                            "alive": bool(ms),
                            "hp": round(_durability(tr, an), 3),
                            "x": pos[0],
                            "y": pos[1],
                        }
                    frames.append({
                        "t": t,
                        "s": sec,
                        "forces": f_frame,
                        "assets": a_frame,
                        "phases": list(d.get("plan_phases") or []),
                        "fired": step_fired,
                        "r": round(float(r_step), 4),
                    })

            primary_guard = roles_info["primary_enemy_force"]
            away_share = (
                first_hit["guards"][primary_guard]["away"]
                if (first_hit and primary_guard and primary_guard in first_hit["guards"])
                else None
            )
            mon_res = monitor.result(first_hit["t"] if first_hit else None, away_share) if monitor else None
            ep_data: dict[str, Any] = {
                "episode": ep_idx,
                "outcome": env.last_detail.get("outcome"),
                "won": env.last_detail.get("outcome") == "success",
                "steps": t,
                "seconds": round(tr.seconds(), 2),
                "total_return": round(total_ret, 3),
                "sizes": init_counts,
                "alive_end": {k: v["alive"] for k, v in tr.summary().items()},
                "target_decay_per_step": round(decay or 0.0, 5),
                "fired": fired,
                "deaths": deaths,
                "first_hit": first_hit,
                "monitor": mon_res,
                "frames": frames,
                "wall_seconds": round(time.time() - t0, 2),
            }
            ep_data.update(_judge_episode(ep_data, roles_info))
            ep_records.append(ep_data)
    finally:
        env.close()

    wins = [e for e in ep_records if e["won"]]
    lams = [e["monitor"]["lam"] for e in wins if e.get("monitor") and e["monitor"].get("lam") is not None]
    summary: dict[str, Any] = {
        "episodes": len(ep_records),
        "wins": len(wins),
        "win_rate": round(len(wins) / max(1, len(ep_records)), 4),
        "verdicts": dict(Counter(e["verdict"] for e in ep_records)),
        "verdicts_in_wins": dict(Counter(e["verdict"] for e in wins)),
        "trigger_fired_episodes": sum(1 for e in ep_records if e["trigger_fired"]),
        "first_hit_episodes": sum(1 for e in ep_records if e["first_hit"] is not None),
        "mean_lam_in_wins": round(sum(lams) / len(lams), 3) if lams else None,
        "max_target_decay": max((e["target_decay_per_step"] for e in ep_records), default=0.0),
    }
    if any(e.get("monitor") for e in ep_records):
        summary["monitor_in_wins"] = {
            "conforms": sum(1 for e in wins if e["monitor"] and e["monitor"].get("conforms") is True),
            "strict": sum(1 for e in wins if e["monitor"] and e["monitor"].get("strict") is True),
        }

    trace_doc = {
        "schema": TRACE_SCHEMA_VERSION,
        "scenario": scenario.name,
        "engine": engine,
        "policy": policy_name,
        "label": label,
        "seed": seed,
        "model": str(model_dir) if model_dir else None,
        "roles": roles_info,
        "regions": regions,
        "forces": forces_meta,
        "terrain": terrain,
        "summary": summary,
        "episodes": ep_records,
    }
    return {"worker_ok": True, "trace": trace_doc}


def main() -> int:
    payload = json.loads(sys.stdin.read())
    try:
        res = _run_trace(payload)
        print(MARKER + json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(MARKER + json.dumps({"worker_ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
