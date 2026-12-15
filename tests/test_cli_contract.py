"""Tests for CLI contract: --json envelope, exit codes 0/1/2, doctor/init/agent-guide."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from stratkit.cli import main


class CliContractTest(unittest.TestCase):
    def test_doctor_json_envelope(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["doctor", "--json"])
        self.assertEqual(rc, 0)
        obj = json.loads(buf.getvalue())
        self.assertEqual(obj["schema"], "stratkit.result.v1")
        self.assertTrue(obj["ok"])
        self.assertEqual(set(obj["summary"]["builtin_patterns"]), {"CovertBypass", "Feint", "IndirectRelief", "Lure", "Trap"})

    def test_init_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "stratkit.toml"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = main(["init", "-o", str(cfg), "--json"])
            self.assertEqual(rc1, 0)
            self.assertTrue(cfg.is_file())

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["init", "-o", str(cfg), "--json"])
            self.assertEqual(rc2, 1)  # refuses overwrite without --force

    def test_agent_guide_outputs_markdown(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["agent-guide"])
        self.assertEqual(rc, 0)
        self.assertIn("stratkit", buf.getvalue())

    def test_missing_file_returns_exit_2(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["audit", "/nonexistent/path/foo.strat", "--json"])
        self.assertEqual(rc, 2)
        obj = json.loads(buf.getvalue())
        self.assertFalse(obj["ok"])
        self.assertEqual(obj["exit_code"], 2)

    def test_terrain_version_skips_xml_declaration(self):
        from stratkit.runtime.dsl_worker import _patch_terrain_xml_version, _terrain_version

        xml = b'<?xml version="1.0" encoding="utf-8"?>\n<TerrainMap version="115"><Info/></TerrainMap>'
        self.assertEqual(_terrain_version(xml), "115")

        # UTF-8 BOM must not cause patching of <?xml version="1.0"?>
        bom_xml = b'\xef\xbb\xbf<?xml version="1.0" encoding="utf-8"?>\n<TerrainMap version="115"><Info/></TerrainMap>'
        self.assertEqual(_terrain_version(bom_xml), "115")
        patched = _patch_terrain_xml_version(bom_xml, "114")
        self.assertTrue(patched.startswith(b"\xef\xbb\xbf"))
        self.assertIn(b'<?xml version="1.0"', patched)
        self.assertEqual(_terrain_version(patched), "114")

    def test_packaged_skill_md_matches_root(self):
        import importlib.resources

        root_skill = Path(__file__).resolve().parents[1] / "SKILL.md"
        pkg_skill = importlib.resources.files("stratkit").joinpath("SKILL.md")
        self.assertEqual(pkg_skill.read_text(encoding="utf-8"), root_skill.read_text(encoding="utf-8"))

    def test_minimal_toml_handles_quotes_and_relative_paths(self):
        from stratkit.config import _parse_toml_minimal, load_site_config

        parsed = _parse_toml_minimal(
            '[paths]\n'
            'a = "val#inside" # trailing comment\n'
            "b = 'single#hash' # comment\n"
            'c = "escaped \\"quote\\" here"\n'
        )
        self.assertEqual(parsed["paths"]["a"], "val#inside")
        self.assertEqual(parsed["paths"]["b"], "single#hash")
        self.assertEqual(parsed["paths"]["c"], 'escaped "quote" here')

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            (base / "sub").mkdir()
            cfg_file = base / "stratkit.toml"
            cfg_file.write_text('[paths]\ncode_root = "sub"\n', encoding="utf-8")
            cfg = load_site_config(cfg_file)
            self.assertEqual(cfg.code_root, base / "sub")

    def test_verify_rejects_half_specified_model_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "stratkit.toml"
            marl = Path(tmp) / "marl"
            marl.mkdir()
            cfg_file.write_text(f'[paths]\nstratagem_marl_dir = "{marl}"\n', encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([
                    "--config", str(cfg_file),
                    "verify", str(tmp), "--strat", str(cfg_file),
                    "--model", str(tmp), "--json",
                ])
            self.assertEqual(rc, 2)
            out = json.loads(buf.getvalue())
            self.assertIn("--run-config", out["error"])

    def test_config_preserves_venv_python_symlink(self):
        import os
        from stratkit.config import load_site_config

        with tempfile.TemporaryDirectory() as tmp:
            real_py = Path(tmp) / "real_python"
            real_py.write_text("", encoding="utf-8")
            venv_bin = Path(tmp) / "myenv" / "bin"
            venv_bin.mkdir(parents=True)
            link_py = venv_bin / "python"
            os.symlink(real_py, link_py)
            cfg_file = Path(tmp) / "stratkit.toml"
            cfg_file.write_text(f'[envs]\nsc2te_python = "{link_py}"\n', encoding="utf-8")
            cfg = load_site_config(cfg_file)
            self.assertEqual(cfg.sc2te_python, Path(os.path.abspath(link_py)))
            self.assertNotEqual(str(cfg.sc2te_python), str(real_py.resolve()))


if __name__ == "__main__":
    unittest.main()
