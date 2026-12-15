# stratkit — Agent Operating Guide (`SKILL.md`)

> Drop this file into your coding agent's context (Claude Code, Codex, Antigravity, Cursor) when developing any StratagemDSL × StarCraft II × MARL scenario.

## Core Operating Principle: Agent-First Data, Human-First Projection

- **Never debug maps or RL runs by eyeballing PNGs or raw replay videos.**
- Always run `stratkit <cmd> ... --json` to read deterministic JSON (`schema: stratkit.result.v1`) and branch on exit codes:
  - `0` = PASS
  - `1` = Gate failed (inspect `findings` and fix the scenario/config)
  - `2` = Setup, parse, or environment error (check `stratkit doctor --json`)
- Save human-friendly HTML/PDF visualization (`stratkit render`) for the final review and presentation stage, projected from the exact same `.trace.json` files you used to diagnose the run.

## Standard Closed-Loop Workflow (Any Stratagem)

1. **Check environment once**:
   ```bash
   stratkit doctor --json
   ```
2. **Probe base maps before designing coordinates** (catches Linux SC2 4.10 `t3Terrain.xml` `version="115"` crashes):
   ```bash
   stratkit map probe assets/base_maps/*.SC2Map --terrain-version --json
   # Fix crashing version-115 base maps into a separate directory:
   stratkit map probe broken.SC2Map --fix-version 114 --out-dir fixed_maps/ --json
   ```
3. **Audit `.strat` statically & check real SC2 `pathing_grid`** (zero GPU cost; distinguishes air vs. ground units):
   ```bash
   stratkit audit maps/*.strat --json
   stratkit map check maps/my_map.strat --ascii --json
   # Full 7-layer build + SC2TE export across strat-rl & sc2te automatically:
   stratkit audit maps/my_map.strat --full -o build --limit 400 --json
   ```
4. **Generate counterfactual twin automatically** (welds trigger transition(s) shut via `intent.pattern`):
   ```bash
   stratkit cf maps/my_map.strat -o maps_cf/my_map_cf.strat --json
   ```
5. **Run minute-scale T1/T2/T3 verification before GPU training** (optionally red-team with an existing frontal QMIX model):
   ```bash
   stratkit verify build/sc2te/my_map --strat maps/my_map.strat --episodes 10 --json
   stratkit verify build/sc2te/my_map --strat maps/my_map.strat \
       --model results/.../1000000 --run-config .../config.json --json
   ```
6. **Run declarative RL experiments & diagnose quantitatively**:
   ```bash
   stratkit exp check jobs.tsv --strict-names --json
   stratkit exp run jobs.tsv --scenarios-dir build/sc2te --dry-run --json
   stratkit exp diag runA=results/.../a.log runB=results/.../b.log --mode windows --json
   stratkit exp diag runA=results/.../a.log --mode diag --json
   ```
7. **Record canonical traces (`stratkit.trace.v1`), diagnose causal funnel, then render for humans**:
   ```bash
   stratkit trace record build/sc2te/my_map --strat maps/my_map.strat --policy plan -o state/plan.trace.json --json
   stratkit trace record build/sc2te/my_map --strat maps/my_map.strat --policy qmix \
       --model ... --run-config ... -o state/qmix.trace.json --json
   stratkit trace diagnose state/plan.trace.json state/qmix.trace.json --json
   stratkit render state/plan.trace.json state/qmix.trace.json -o playback.html
   ```
8. **Audit & package final submission cleanly**:
   ```bash
   stratkit release ./submission_dir -o submission.zip --check-latex ./submission_dir/report/main.tex --json
   ```

## Hard Rules for Agents

- **Never trust `win_rate` alone.** Always run `stratkit trace diagnose` and verify `strict_rate_in_wins` and relocation share $\lambda$.
- **Never trust scripted frontal assault (`direct`/`focus`) `0/N` as proof of necessity.** Always verify with a counterfactual map (`stratkit cf`) under QMIX or adversarial checkpoint replay.
- **Keep machine-specific paths in `stratkit.toml` (gitignored), never inside `.strat` or submitted scripts.**
- **For custom patterns outside the 5 built-ins (`Lure`, `Feint`, `IndirectRelief`, `CovertBypass`, `Trap`), pass `--adapter custom.json`.**
