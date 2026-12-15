"""Tests for cross-pattern audit and lossless counterfactual generation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from stratkit.cli import main
from stratkit.commands.counterfactual import generate_counterfactual_source
from stratkit.patterns import resolve_roles
from stratkit.strat_parser import parse_strat_text

SHORTCUT_LURE = """\
// Base map: StratagemDSL-RL/assets/base_maps/gmzz_te.SC2Map
strategy TwoLayerShortcut {
  world {
    force bait { side = ally; role = "bait"; }
    force strike { side = ally; role = "strike"; }
    force outer { side = enemy; }
    force inner { side = enemy; }
    asset hq { side = enemy; }
    region lure_z;
  }
  intent {
    pattern Lure {
      bait = bait;
      enemy = inner;
      stronghold = hq;
      lure_zone = lure_z;
      relocation_target = lure_z;
      strike_force = strike;
    }
    primary destroyed(hq);
  }
  plan {
    start [watch];
    phase watch {}
    phase lured { do { attack(strike, hq); } }
    phase support {}
    phase win { terminal success; }
    transition bait_lures: watch -> lured {
      on enter(bait, lure_z);
      when alive(inner);
      do { retarget(inner, lure_z); }
    }
    transition inner_helps_outer: watch -> support {
      on unit_attacked(outer, strike);
      when alive(inner);
      do { attack(inner, strike); }
    }
    transition done: lured -> win { when destroyed(hq); }
  }
  binding sc2 {
    bait = unit_group(owner=1, unit_type="Zergling", count=2, spawn=point_xy(10, 10));
    strike = unit_group(owner=1, unit_type="Roach", count=6, spawn=point_xy(20, 20));
    outer = unit_group(owner=2, unit_type="Hydralisk", count=6, spawn=point_xy(30, 30));
    inner = unit_group(owner=2, unit_type="Marauder", count=6, spawn=point_xy(40, 40));
    hq = unit(owner=2, unit_type="CommandCenter", at=point_xy(42, 42));
    lure_z = circle(center=point_xy(10, 10), radius=6);
  }
}
"""

FEINT_SAMPLE = """\
// Base map: StratagemDSL-RL/assets/base_maps/wzsy_te.SC2Map
strategy SampleFeint {
  world {
    force decoy { side = ally; role = "decoy"; }
    force main { side = ally; role = "main_attack"; }
    force defenders { side = enemy; role = "mobile_defense"; }
    asset real { side = enemy; role = "real_target"; }
    asset fake { side = enemy; role = "fake_target"; }
    region trigger_zone;
    region real_core;
  }
  intent {
    pattern Feint {
      decoy = decoy;
      fake_target = fake;
      defenders = defenders;
      main_force = main;
      real_target = real;
    }
    primary destroyed(real);
  }
  semantics {
    derive exposed = count(defenders) >= 4;
  }
  plan {
    start [feint];
    phase feint { do { move(decoy, trigger_zone); } }
    phase observe {}
    phase strike { do { attack(main, real); } }
    phase caught {}
    phase win { terminal success; }
    transition induce: feint -> observe {
      on enter(decoy, trigger_zone);
      when alive(main) and alive(defenders);
      do { retarget(defenders, fake); }
      priority 10;
    }
    transition punish: feint -> caught {
      on enter(main, real_core);
      when alive(defenders);
      do { attack(defenders, main); }
      priority 5;
    }
    transition exploit: observe -> strike { when exposed; }
    transition done: strike -> win { when destroyed(real); }
  }
  binding sc2 {
    decoy = unit_group(owner=1, unit_type="WarpPrism", count=3, spawn=point_xy(10, 50));
    main = unit_group(owner=1, unit_type="Immortal", count=4, spawn=point_xy(40, 30));
    defenders = unit_group(owner=2, unit_type="Marine", count=10, spawn=point_xy(30, 20));
    real = unit(owner=2, unit_type="Barracks", at=point_xy(30, 18));
    fake = unit(owner=2, unit_type="CommandCenter", at=point_xy(15, 55));
    trigger_zone = circle(center=point_xy(15, 55), radius=8);
    real_core = circle(center=point_xy(30, 18), radius=8);
  }
}
"""


class AuditAndCounterfactualTest(unittest.TestCase):
    def test_audit_detects_alternative_relocation_shortcut(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shortcut.strat"
            p.write_text(SHORTCUT_LURE, encoding="utf-8")
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["audit", str(p), "--strict", "--json"])
            self.assertEqual(rc, 1)  # strict fails on shortcut warning
            out = json.loads(buf.getvalue())
            codes = [f["code"] for f in out["findings"]]
            self.assertIn("A010_ALT_GUARD_RELOCATION", codes)

    def test_feint_punish_is_not_flagged_as_shortcut_and_cf_welds_induce(self):
        doc = parse_strat_text(FEINT_SAMPLE)
        roles = resolve_roles(doc)
        self.assertEqual(roles.trigger_transitions, ["induce"])

        cf_text, disabled = generate_counterfactual_source(doc, roles.trigger_transitions, "SampleFeintNoFeint")
        self.assertEqual(disabled, ["induce"])
        self.assertIn("strategy SampleFeintNoFeint {", cf_text)
        self.assertIn("when (alive(main) and alive(defenders)) and after(100000);", cf_text)
        # Ensure original base map header stays on line 1
        self.assertTrue(cf_text.splitlines()[0].startswith("// Base map:"))

        # Audit should classify `punish` into punish bucket, NOT alternative_shortcut
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "feint.strat"
            p.write_text(FEINT_SAMPLE, encoding="utf-8")
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["audit", str(p), "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            rep = out["data"][0]
            self.assertEqual(rep["relocation_audit"]["alternative_shortcut"], [])
            self.assertEqual(len(rep["relocation_audit"]["punish"]), 1)

    def test_cf_handles_comment_strategy_and_duplicate_transitions_and_phase_body_triggers(self):
        src = (
            "// Base map: StratagemDSL-RL/assets/base_maps/sdjx_te.SC2Map\n"
            "// Note: earlier draft of strategy PhaseTriggerLure {\n"
            "strategy PhaseTriggerLure {\n"
            "  world {\n"
            "    force bait { side = ally; }\n"
            "    force strike { side = ally; }\n"
            "    force guard { side = enemy; }\n"
            "    asset hq { side = enemy; }\n"
            "    region lz;\n"
            "  }\n"
            "  intent {\n"
            "    pattern Lure { bait = bait; enemy = guard; stronghold = hq; lure_zone = lz; relocation_target = lz; strike_force = strike; }\n"
            "    primary destroyed(hq);\n"
            "  }\n"
            "  plan {\n"
            "    start [init];\n"
            "    phase init {}\n"
            "    phase lured { do { retarget(guard, lz); attack(strike, hq); } }\n"
            "    phase win { terminal success; }\n"
            "    transition trig: init -> lured {\n"
            "      on enter(bait, lz);\n"
            "      when alive(guard);\n"
            "    }\n"
            "    transition done: lured -> win { when destroyed(hq); }\n"
            "  }\n"
            "}\n"
        )
        doc = parse_strat_text(src)
        roles = resolve_roles(doc)
        # Enemy relocation action lives in entered phase `lured`, not transition body
        self.assertEqual(roles.trigger_transitions, ["trig"])
        # Duplicate transitions must be deduplicated, and comment line must stay untouched
        cf_text, disabled = generate_counterfactual_source(doc, ["trig", "trig"], "PhaseTriggerLureNoLure")
        self.assertEqual(disabled, ["trig"])
        self.assertIn("// Note: earlier draft of strategy PhaseTriggerLure {", cf_text)
        self.assertIn("strategy PhaseTriggerLureNoLure {", cf_text)
        self.assertEqual(cf_text.count("after(100000)"), 1)


if __name__ == "__main__":
    unittest.main()
