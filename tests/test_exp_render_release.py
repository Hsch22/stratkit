"""Tests for exp check/diag, trace diagnose, HTML render, and release hygiene/UTF-8 zip."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

from stratkit import TRACE_SCHEMA_VERSION
from stratkit.cli import main

SAMPLE_LOG = """\
Recent Stats | t_env: 50000 | battle_won_mean: 0.10 | test_battle_won_mean: 0.12 | test_ep_length_mean: 90.0 | q_taken_mean: 1.2 | target_mean: 1.25 | td_error_abs: 0.08 | grad_norm: 2.1 | ep_length_mean: 92.0
Recent Stats | t_env: 150000 | battle_won_mean: 0.85 | test_battle_won_mean: 0.90 | test_ep_length_mean: 45.0 | q_taken_mean: 3.1 | target_mean: 3.12 | td_error_abs: 0.04 | grad_norm: 1.1 | ep_length_mean: 48.0
Recent Stats | t_env: 250000 | battle_won_mean: 0.20 | test_battle_won_mean: 0.18 | test_ep_length_mean: 88.0 | q_taken_mean: 2.9 | target_mean: 2.91 | td_error_abs: 0.02 | grad_norm: 0.5 | ep_length_mean: 86.0
"""

SAMPLE_TRACE = {
    "schema": TRACE_SCHEMA_VERSION,
    "scenario": "demo_feint",
    "engine": "fake",
    "policy": "plan",
    "label": "PlanFollower (fake)",
    "seed": 1,
    "model": None,
    "roles": {
        "pattern": "Feint",
        "chinese_name": "声东击西",
        "obligations": ["C101", "C102", "C103"],
        "stimulus_actors": ["decoy"],
        "enemy_forces": ["defenders"],
        "primary_enemy_force": "defenders",
        "exploit_forces": ["main"],
        "primary_target": "real",
        "trigger_transitions": ["induce"],
    },
    "regions": [{"name": "trigger_zone", "x": 20.0, "y": 50.0, "r": 8.0}],
    "forces": {
        "decoy": {"side": "ally", "kind": "force", "role": "decoy", "count": 2, "spawn": [20.0, 48.0]},
        "main": {"side": "ally", "kind": "force", "role": "main_attack", "count": 4, "spawn": [50.0, 20.0]},
        "defenders": {"side": "enemy", "kind": "force", "role": "mobile_defense", "count": 6, "spawn": [35.0, 20.0]},
        "real": {"side": "enemy", "kind": "asset", "role": "real_target", "count": 1, "spawn": [35.0, 15.0]},
    },
    "terrain": {"width": 64, "height": 64, "grid": None},
    "summary": {"episodes": 1, "wins": 1, "win_rate": 1.0, "mean_lam_in_wins": 0.833, "max_target_decay": 0.0},
    "episodes": [
        {
            "episode": 0,
            "outcome": "success",
            "won": True,
            "steps": 20,
            "seconds": 14.0,
            "total_return": 12.5,
            "verdict": "stratagem_raid",
            "trigger_fired": [["induce", 2, 1.4]],
            "fired": [["induce", 2, 1.4], ["exploit", 10, 7.0]],
            "first_hit": {"t": 14, "s": 9.8, "guards": {"defenders": {"dead": 0.167, "at_post": 0.0, "away": 0.833}}},
            "monitor": {
                "complete_derives": True,
                "derive_mapping": {"stimulus": "feint_shown", "shift": "defenders_pulled", "window": "exposed"},
                "first": {"feint_shown": 2, "defenders_pulled": 8, "exposed": 10},
                "obligations": {"C101": True, "C102": True, "C103": True},
                "conforms": True,
                "strict": True,
                "lam": 0.833,
            },
            "frames": [
                {
                    "t": 1, "s": 0.7,
                    "forces": {
                        "decoy": {"n": 2, "cx": 20.0, "cy": 48.0, "pts": [[20.0, 48.0], [21.0, 48.0]]},
                        "main": {"n": 4, "cx": 50.0, "cy": 20.0, "pts": [[50.0, 20.0]]},
                        "defenders": {"n": 6, "cx": 35.0, "cy": 20.0, "pts": [[35.0, 20.0]]},
                    },
                    "assets": {"real": {"alive": True, "hp": 1.0, "x": 35.0, "y": 15.0}},
                    "phases": ["feint"], "fired": [], "r": 0.0,
                },
                {
                    "t": 20, "s": 14.0,
                    "forces": {
                        "decoy": {"n": 2, "cx": 20.0, "cy": 50.0, "pts": [[20.0, 50.0]]},
                        "main": {"n": 4, "cx": 36.0, "cy": 16.0, "pts": [[36.0, 16.0]]},
                        "defenders": {"n": 5, "cx": 22.0, "cy": 48.0, "pts": [[22.0, 48.0]]},
                    },
                    "assets": {"real": {"alive": False, "hp": 0.0, "x": 35.0, "y": 15.0}},
                    "phases": ["win"], "fired": ["finish"], "r": 10.0,
                },
            ],
        }
    ],
}


class ExpRenderReleaseTest(unittest.TestCase):
    def test_exp_check_canonical_naming(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = Path(tmp) / "jobs.tsv"
            jobs.write_text(
                "# name\tvariant\textras\n"
                "m1_obs-potential_t2050k_s1\tm1\tenv_args.obs_plan_phase=True env_args.reward_phase=1.0 env_args.reward_phase_mode=potential seed=1\n"
                "bad_name\tm1\tseed=2\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["exp", "check", str(jobs), "--strict-names", "--json"])
            self.assertEqual(rc, 1)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["data"][0]["match"])
            self.assertFalse(out["data"][1]["match"])
            self.assertEqual(out["data"][1]["canonical"], "m1_none_t2050k_s2")

    def test_exp_diag_detects_collapse(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text(SAMPLE_LOG, encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["exp", "diag", f"m3={log}", "--mode", "windows", "--window", "100000", "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["data"]["m3"]["last_over_best"], 0.2)
            self.assertIn("collapsed", out["data"]["m3"]["diagnosis"])

    def test_trace_diagnose_and_render_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp) / "plan.trace.json"
            tp.write_text(json.dumps(SAMPLE_TRACE), encoding="utf-8")
            hp = Path(tmp) / "out.html"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["trace", "diagnose", str(tp), "--json"])
            self.assertEqual(rc, 0)
            d = json.loads(buf.getvalue())["data"][0]
            self.assertEqual(d["funnel"]["5_strict_stratagem_won"], 1)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["render", str(tp), "-o", str(hp), "--json"])
            self.assertEqual(rc2, 0)
            html_txt = hp.read_text(encoding="utf-8")
            self.assertIn("stratkit render", html_txt)
            self.assertIn("demo_feint", html_txt)

    def test_release_catches_leaks_and_packs_utf8_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "提交目录"
            sub.mkdir()
            (sub / "实验报告.txt").write_text("clean content\n", encoding="utf-8")
            (sub / "leak.md").write_text("path=/mnt/cfs/secret\n", encoding="utf-8")
            (sub / "report 2.zip").write_bytes(b"dup")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["release", str(sub), "-o", str(Path(tmp) / "out.zip"), "--json"])
            self.assertEqual(rc, 1)
            codes = {f["code"] for f in json.loads(buf.getvalue())["findings"]}
            self.assertIn("R003_SYNC_CONFLICT", codes)
            self.assertIn("R004_MACHINE_PATH_LEAK", codes)

            # Fix leaks and verify clean UTF-8 zip
            (sub / "leak.md").unlink()
            (sub / "report 2.zip").unlink()
            zpath = Path(tmp) / "clean.zip"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["release", str(sub), "-o", str(zpath), "--json"])
            self.assertEqual(rc2, 0)
            with zipfile.ZipFile(zpath) as zf:
                infos = zf.infolist()
                self.assertTrue(all(i.flag_bits & 0x800 for i in infos if not i.filename.isascii()))

    def test_exp_diag_bare_log_and_window_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "runA.log"
            log.write_text(SAMPLE_LOG, encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["exp", "diag", str(log), "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertIn("runA", out["data"])

            buf_bad = io.StringIO()
            with redirect_stdout(buf_bad):
                rc_bad = main(["exp", "diag", str(log), "--window", "0", "--json"])
            self.assertEqual(rc_bad, 2)

    def test_trace_diagnose_empty_episodes_not_100pct_win(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_trace = dict(SAMPLE_TRACE, episodes=[])
            tp = Path(tmp) / "empty.trace.json"
            tp.write_text(json.dumps(empty_trace), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["trace", "diagnose", str(tp), "--json"])
            self.assertEqual(rc, 0)
            d = json.loads(buf.getvalue())["data"][0]
            self.assertEqual(d["bottleneck"], "no_episodes")
            self.assertIsNone(d["win_rate"])

    def test_release_rejects_self_zip_and_bad_forbid_regex(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "pkg"
            sub.mkdir()
            (sub / "ok.txt").write_text("clean\n", encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["release", str(sub), "-o", str(sub / "nested.zip"), "--json"])
            self.assertEqual(rc, 2)
            self.assertIn("outside", json.loads(buf.getvalue())["error"])

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["release", str(sub), "--forbid", "[unclosed", "--json"])
            self.assertEqual(rc2, 2)
            self.assertIn("regex", json.loads(buf2.getvalue())["error"])

    def test_render_html_escaping_and_nonsquare_canvas(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = json.loads(json.dumps(SAMPLE_TRACE))
            tr["terrain"] = {"width": 128, "height": 64, "grid": None}
            tp = Path(tmp) / "tr.trace.json"
            tp.write_text(json.dumps(tr), encoding="utf-8")
            hp = Path(tmp) / "out.html"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["render", str(tp), "-o", str(hp), "--json"])
            self.assertEqual(rc, 0)
            html_txt = hp.read_text(encoding="utf-8")
            self.assertIn("function esc(", html_txt)
            self.assertIn("Math.round(640 * (H / W))", html_txt)


if __name__ == "__main__":
    unittest.main()
