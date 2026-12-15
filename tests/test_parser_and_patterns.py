"""Unit tests for .strat parsing and all 5 built-in PatternAdapters + custom adapters."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from stratkit.patterns import BUILTIN_ADAPTERS, load_custom_adapter, resolve_roles
from stratkit.strat_parser import parse_strat_file, parse_strat_text

LURE_SAMPLE = """\
// Base map: StratagemDSL-RL/assets/base_maps/sdjx_te.SC2Map
strategy DemoLure {
  world {
    force bait { side = ally; role = "bait"; }
    force strike { side = ally; role = "strike"; }
    force guard { side = enemy; role = "guard"; }
    asset stronghold { side = enemy; role = "stronghold"; }
    region lure_zone;
    region guard_post;
  }
  intent {
    pattern Lure {
      bait = bait;
      enemy = guard;
      stronghold = stronghold;
      lure_zone = lure_zone;
      relocation_target = lure_zone;
      strike_force = strike;
    }
    primary destroyed(stronghold);
    success destroyed(stronghold);
    failure not alive(strike);
  }
  semantics {
    derive bait_shown = count_in(bait, lure_zone) >= 1;
    derive guard_relocated = count_in(guard, guard_post) <= 1;
    derive stronghold_exposed = guard_relocated and alive(stronghold);
  }
  plan {
    start [init, watch];
    phase init { do { move(bait, lure_zone); } }
    phase lured { do { attack(strike, stronghold); } }
    phase win { terminal success; }
    phase watch {}
    phase loss { terminal failure; }
    transition bait_shows: init -> lured {
      on enter(bait, lure_zone);
      when alive(guard);
      do { retarget(guard, lure_zone); }
      priority 10;
    }
    transition done: lured -> win { when destroyed(stronghold); priority 10; }
    transition fail: watch -> loss { when not alive(strike); priority 0; }
  }
  binding sc2 {
    bait = unit_group(owner=1, unit_type="Zergling", count=2, spawn=point_xy(10.0, 10.0));
    strike = unit_group(owner=1, composition=[unit(unit_type="Roach", count=4), unit(unit_type="Mutalisk", count=2)], spawn=point_xy(20.0, 20.0));
    guard = unit_group(owner=2, unit_type="Marauder", count=6, spawn=point_xy(40.0, 40.0));
    stronghold = unit(owner=2, unit_type="CommandCenter", at=point_xy(42.0, 42.0));
    lure_zone = circle(center=point_xy(12.0, 12.0), radius=6.0);
    guard_post = circle(center=point_xy(40.0, 40.0), radius=8.0);
  }
}
"""

SYNTHETIC_PATTERNS = {
    "IndirectRelief": """\
strategy DemoRelief {
  world {
    force relief { side = ally; }
    force enemy_siege { side = enemy; }
    asset ally_hq { side = ally; }
    asset enemy_expo { side = enemy; }
    region expo_zone;
  }
  intent {
    pattern IndirectRelief {
      relief_force = relief;
      pressure_force = enemy_siege;
      protected_target = ally_hq;
      diversion_target = enemy_expo;
    }
    primary defeated(enemy_siege);
  }
  semantics {
    derive threat_shown = count_in(relief, expo_zone) >= 1;
    derive pressure_redirected = count_in(enemy_siege, expo_zone) >= 2;
    derive pressure_reduced = pressure_redirected and alive(ally_hq);
  }
  plan {
    start [divert];
    phase divert { do { attack(relief, enemy_expo); } }
    phase intercept { do { attack(relief, enemy_siege); } }
    phase win { terminal success; }
    transition draw_back: divert -> intercept {
      on enter(relief, expo_zone);
      when alive(enemy_siege);
      do { retarget(enemy_siege, relief); }
    }
    transition done: intercept -> win { when not alive(enemy_siege); }
  }
  binding sc2 {
    relief = unit_group(owner=1, unit_type="Phoenix", count=4, spawn=point_xy(15.0, 15.0));
    enemy_siege = unit_group(owner=2, unit_type="Hydralisk", count=8, spawn=point_xy(50.0, 50.0));
    ally_hq = unit(owner=1, unit_type="Nexus", at=point_xy(55.0, 55.0));
    enemy_expo = unit(owner=2, unit_type="Hatchery", at=point_xy(10.0, 50.0));
    expo_zone = circle(center=point_xy(10.0, 50.0), radius=8.0);
  }
}
""",
    "CovertBypass": """\
strategy DemoBypass {
  world {
    force ninja { side = ally; }
    force wall { side = enemy; }
    asset rear_base { side = enemy; }
    region flank_zone;
  }
  intent {
    pattern CovertBypass {
      covert_force = ninja;
      blocker = wall;
      rear_region = flank_zone;
      target = rear_base;
    }
    primary destroyed(rear_base);
  }
  semantics {
    derive concealed = alive(ninja);
    derive bypassed = count_in(ninja, flank_zone) >= 2;
    derive target_exposed = bypassed;
  }
  plan {
    start [sneak];
    phase sneak { do { move(ninja, flank_zone); } }
    phase raid { do { attack(ninja, rear_base); } }
    phase win { terminal success; }
    transition flank_in: sneak -> raid {
      on enter(ninja, flank_zone);
      when alive(ninja);
    }
    transition done: raid -> win { when destroyed(rear_base); }
  }
  binding sc2 {
    ninja = unit_group(owner=1, unit_type="Banshee", count=4, spawn=point_xy(10.0, 10.0));
    wall = unit_group(owner=2, unit_type="SiegeTank", count=4, spawn=point_xy(30.0, 30.0));
    rear_base = unit(owner=2, unit_type="CommandCenter", at=point_xy(60.0, 60.0));
    flank_zone = circle(center=point_xy(55.0, 55.0), radius=6.0);
  }
}
""",
    "Trap": """\
strategy DemoTrap {
  world {
    force bait_unit { side = ally; }
    force ambushers { side = ally; }
    force enemy_army { side = enemy; }
    region choke;
  }
  intent {
    pattern Trap {
      enemy = enemy_army;
      lure = bait_unit;
      way_out = choke;
      trap_force = ambushers;
      objective = enemy_army;
    }
    primary defeated(enemy_army);
  }
  semantics {
    derive enemy_committed = count_in(enemy_army, choke) >= 3;
    derive enemy_isolated = enemy_committed;
  }
  plan {
    start [draw_in];
    phase draw_in { do { move(bait_unit, choke); } }
    phase spring { do { attack(ambushers, enemy_army); } }
    phase win { terminal success; }
    transition close_door: draw_in -> spring {
      on enter(bait_unit, choke);
      when enemy_committed;
    }
    transition done: spring -> win { when not alive(enemy_army); }
  }
  binding sc2 {
    bait_unit = unit_group(owner=1, unit_type="Hellion", count=2, spawn=point_xy(20.0, 20.0));
    ambushers = unit_group(owner=1, unit_type="Immortal", count=6, spawn=point_xy(40.0, 20.0));
    enemy_army = unit_group(owner=2, unit_type="Roach", count=8, spawn=point_xy(30.0, 40.0));
    choke = circle(center=point_xy(30.0, 25.0), radius=6.0);
  }
}
""",
}


class ParserAndPatternsTest(unittest.TestCase):
    def test_builtin_adapters_cover_all_five_patterns(self):
        self.assertEqual(
            set(BUILTIN_ADAPTERS.keys()),
            {"Lure", "Feint", "IndirectRelief", "CovertBypass", "Trap"},
        )

    def test_parse_lure_and_air_ground_classification(self):
        doc = parse_strat_text(LURE_SAMPLE)
        self.assertEqual(doc.name, "DemoLure")
        self.assertEqual(doc.base_map_rel, "assets/base_maps/sdjx_te.SC2Map")
        self.assertFalse(doc.bindings["bait"].is_air_only)
        self.assertTrue(doc.bindings["strike"].has_ground_units)
        self.assertEqual(doc.bindings["strike"].total_count, 6)

        roles = resolve_roles(doc)
        self.assertEqual(roles.pattern, "Lure")
        self.assertEqual(roles.stimulus_actors, ["bait"])
        self.assertEqual(roles.primary_enemy_force, "guard")
        self.assertEqual(roles.exploit_forces, ["strike"])
        self.assertEqual(roles.primary_target, "stronghold")
        self.assertEqual(roles.trigger_transitions, ["bait_shows"])
        self.assertEqual(roles.exploit_phases, ["lured"])
        self.assertEqual(roles.derive_mapping, {
            "stimulus": "bait_shown",
            "shift": "guard_relocated",
            "window": "stronghold_exposed",
        })

    def test_synthetic_other_three_patterns(self):
        for pat_name, src in SYNTHETIC_PATTERNS.items():
            with self.subTest(pattern=pat_name):
                doc = parse_strat_text(src)
                roles = resolve_roles(doc)
                self.assertEqual(roles.pattern, pat_name)
                self.assertTrue(roles.trigger_transitions, f"no triggers found for {pat_name}")
                self.assertTrue(roles.exploit_phases, f"no exploit phases found for {pat_name}")
                self.assertIsNotNone(roles.derive_mapping["stimulus"])
                self.assertIsNotNone(roles.derive_mapping["shift"])
                self.assertIsNotNone(roles.derive_mapping["window"])

    def test_air_only_detection(self):
        doc = parse_strat_text(SYNTHETIC_PATTERNS["CovertBypass"])
        self.assertTrue(doc.bindings["ninja"].is_air_only)
        self.assertFalse(doc.bindings["wall"].is_air_only)

    def test_custom_json_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            ap = Path(tmp) / "pincer.json"
            ap.write_text(json.dumps({
                "name": "Pincer",
                "chinese_name": "两面夹击",
                "obligations": ["C201", "C202"],
                "stimulus_actor_key": "anvil",
                "enemy_force_key": "target_force",
                "exploit_force_key": "hammer",
                "primary_target_key": "target_force",
                "stimulus_derives": ["engaged"],
                "shift_derives": ["pinned"],
                "window_derives": ["flank_open"],
            }), encoding="utf-8")
            ad = load_custom_adapter(ap)
            self.assertEqual(ad.name, "Pincer")
            self.assertEqual(ad.obligations, ("C201", "C202"))


if __name__ == "__main__":
    unittest.main()
