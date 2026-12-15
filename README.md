# `stratkit`

> **Agent-friendly CLI workbench for StratagemDSL × StarCraft II × MARL**  
> *One structured data source for both AI agents (machine-verifiable closed loops) and humans (interactive HTML playbacks & clean submissions).*

`stratkit` complements the upstream `strat` compiler (`StratagemDSL-RL`) by automating everything **around** compilation: SC2 binary & pathing probes, cross-pattern static shortcut auditing, automatic counterfactual generation, dual-frontend differential/constructive fuzzing, T1–T3 causal verification, declarative PyMARL2 experiment ops, canonical trace recording (`stratkit.trace.v1`), offline HTML playback rendering, and release hygiene packaging.

---

## Install

Requires **Python ≥ 3.10** with **zero mandatory third-party dependencies**:

```bash
git clone https://github.com/Hsch22/stratkit.git
pip install -e ./stratkit

# Or install directly without cloning:
pip install "git+https://github.com/Hsch22/stratkit.git"

# Optional YAML adapter support:
pip install -e "./stratkit[yaml]"
```

Verify installation and discover local/remote environments:

```bash
stratkit doctor
```

To bind your `StratagemDSL-RL`, `StratagemDSL-MARL`, `pymarl2`, `strat-rl` (Py3.12), `sc2te` (Py3.10), and `SC2PATH` locations without hardcoding paths into source code:

```bash
stratkit init          # creates stratkit.toml (keep out of git / submissions)
```

---

## Supported Stratagem Patterns (Zero Hardcoding)

`stratkit` resolves roles and causal obligations directly from `intent { pattern <Name> { ... } }` rather than brittle `world.role` strings:

| Pattern | Stratagem | Obligations | Built-in Role Keys |
| --- | --- | --- | --- |
| `Lure` | 调虎离山 | `C111–C113` | `bait`, `enemy`, `stronghold`, `lure_zone`, `relocation_target`, `strike_force` |
| `Feint` | 声东击西 | `C101–C103` | `decoy`, `fake_target`, `defenders`, `main_force`, `real_target` |
| `IndirectRelief` | 围魏救赵 | `C121–C123` | `relief_force`, `pressure_force`, `protected_target`, `diversion_target` |
| `CovertBypass` | 暗度陈仓 | `C131–C132` | `covert_force`, `blocker`, `rear_region`, `target` |
| `Trap` | 关门捉贼 | `C141–C142` | `enemy`, `lure`, `way_out`, `trap_force`, `objective` |
| *Custom* | Any | User-defined | Pass `--adapter custom.json` (or `.yaml`) |

---

## Command Reference

Every command supports `--json` (standardized `stratkit.result.v1` envelope) and exit codes `0` (PASS), `1` (gate fail), `2` (error).

| Layer | Command | Offline? | Purpose |
| --- | --- | --- | --- |
| **Setup** | `stratkit init` / `doctor` / `agent-guide` | Yes | Create `stratkit.toml`, inspect envs, print Agent `SKILL.md` |
| **Perception** | `stratkit map probe <MAP...> [--terrain-version] [--fix-version 114 --out-dir DIR]` | MPQ only with `--skip-sc2` | Sweep SC2 map loading + inspect/patch `t3Terrain.xml` (`115 → 114`) via StormLib |
| **Perception** | `stratkit map check <STRAT> [--ascii]` | Needs SC2 | Check real SC2 `pathing_grid` connectivity (auto-skips air-only units) + compact ASCII grid |
| **Static Audit** | `stratkit audit <STRAT...> [--full -o build]` | Static: Yes<br>`--full`: Needs DSL+MARL | Cross-pattern shortcut/relocation audit, derive coverage, off-creep & same-side `retarget` warnings; `--full` runs all 7 layers across `strat-rl` & `sc2te` |
| **Counterfactual** | `stratkit cf <STRAT> -o <OUT.strat>` | Yes | Auto-disable pattern trigger transition(s) (`and after(100000)`) preserving 7-layer buildability |
| **Red-Team** | `stratkit fuzz [STRAT...] [-n 2000]` | Needs `strat-rl` | Lark vs. ANTLR mutation differential test + constructive F1 (keyword gluing), F2 (`unparse` recursion drop), F3 (`to_dict()` `True==1.0`) probes |
| **Verify** | `stratkit verify <SCENARIO> --strat <STRAT> [--engine sc2\|fake]` | Needs `sc2te` | Fast T1 (`plan`), T2 (`direct`/`focus`), T3 (`plan_notrigger`/`plan_early`) + optional adversarial QMIX gate |
| **Trace** | `stratkit trace record` / `trace diagnose` | `diagnose`: Yes | Record canonical `stratkit.trace.v1` JSON with `PatternMonitor` ($\lambda$, obligations) & compute 4-stage causal funnel |
| **Experiments** | `stratkit exp check` / `run` / `diag` / `gate` | `check`/`diag`: Yes | Validate `jobs.tsv` canonical naming, GPU reservation + 60s settle anti-race launcher, window/TD/Q diagnosis, checkpoint early-stop gate |
| **Projection** | `stratkit render <TRACE...> -o compare.html` | Yes | Project one or more `.trace.json` files into a zero-dependency interactive multi-policy HTML playback |
| **Release** | `stratkit release <DIR> -o submit.zip [--check-latex main.tex]` | Yes | Scan for host path leaks, `.DS_Store`, cloud-sync duplicates (`* 2.*`), verify 3-pass XeLaTeX, and pack cross-platform UTF-8 (`0x800`) ZIP |

---

## Using with AI Coding Agents

Run `stratkit agent-guide` (or copy [SKILL.md](SKILL.md) into your project's agent instructions). Every agent loop follows:

```text
map probe -> map check -> audit -> cf -> verify -> exp run/diag -> trace diagnose -> render -> release
```

## Benchmarks & Tests

- See [BENCHMARK.md](BENCHMARK.md) for the B1–B6 real-SC2 quantitative comparison (39 base maps + 10 Lure/Feint scenarios).
- Run the offline unit test suite (stdlib `unittest`, zero external dependencies):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
