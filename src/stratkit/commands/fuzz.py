"""`stratkit fuzz`: Dual-frontend (Lark vs ANTLR) differential + constructive red-team suite.

Bridges into `strat-rl` (Python 3.12) to run:
  1. Corpus parse parity (Lark vs ANTLR strict AST equality)
  2. N single-character random mutations (catching lexer/whitespace/comment divergences)
  3. Constructive red-team probes:
     - F1: Lark contextual-lexer keyword gluing (`onenter`, `priority10`, `doparallel`, `a andb`, ...)
     - F2: `unparse` unconditional parenthesization recursion depth amplification
     - F3: `to_dict()` BoolExpr(True) == NumberExpr(1.0) equality conflation
"""
from __future__ import annotations

from pathlib import Path

from stratkit.config import SiteConfig
from stratkit.output import EXIT_ERROR, EXIT_GATE_FAIL, EXIT_OK, CommandResult, emit
from stratkit.runtime.bridge import BridgeError, run_worker


def run_fuzz(
    files: list[Path],
    cfg: SiteConfig,
    n_mutations: int,
    seed: int,
    constructive: bool,
    strict: bool,
    as_json: bool,
) -> int:
    if n_mutations < 0:
        return emit(
            CommandResult(command="fuzz", ok=False, exit_code=EXIT_ERROR, error=f"--mutations must be >= 0, got {n_mutations}"),
            as_json,
        )
    if not files and not constructive:
        return emit(
            CommandResult(
                command="fuzz",
                ok=False,
                exit_code=EXIT_ERROR,
                error="Provide at least one .strat file or omit --no-constructive to run constructive F1-F3 probes.",
            ),
            as_json,
        )
    resolved_files = [p.resolve() for p in files]
    missing = [str(p) for p in resolved_files if not p.is_file()]
    if missing:
        return emit(
            CommandResult(command="fuzz", ok=False, exit_code=EXIT_ERROR, error=f"Corpus file(s) not found: {missing}"),
            as_json,
        )
    effective_mutations = n_mutations if resolved_files else 0
    payload = {
        "action": "fuzz",
        "files": [str(p) for p in resolved_files],
        "n_mutations": effective_mutations,
        "seed": seed,
        "constructive": constructive,
    }
    try:
        res_data = run_worker(
            python_exe=cfg.strat_rl_python,
            env_label="strat-rl",
            worker_module="stratkit.runtime.dsl_worker",
            payload=payload,
            cfg=cfg,
            cwd=cfg.stratagem_dsl_dir,
            timeout=max(120, n_mutations // 2 + 60),
        )
    except BridgeError as exc:
        return emit(CommandResult(command="fuzz", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    corpus = res_data["corpus"]
    mut = res_data["mutations"]
    cons = res_data.get("constructive", {})

    findings = []
    corpus_bad = [c for c in corpus if not (c["lark_ok"] and c["antlr_ok"] and c["same_ast"])]
    for c in corpus_bad:
        findings.append({
            "severity": "error",
            "code": "FZ01_CORPUS_PARITY_FAIL",
            "location": c["file"],
            "message": f"lark_ok={c['lark_ok']} antlr_ok={c['antlr_ok']} same_ast={c['same_ast']}",
        })
    if mut["both_accept_diff_ast"] > 0:
        findings.append({
            "severity": "error",
            "code": "FZ02_AST_MISMATCH",
            "location": "mutations",
            "message": f"{mut['both_accept_diff_ast']} mutations accepted by both frontends with DIFFERENT ASTs.",
        })
    if mut["lark_only"] > 0 or mut["antlr_only"] > 0:
        findings.append({
            "severity": "warn",
            "code": "FZ03_LEXER_DIVERGENCE",
            "location": "mutations",
            "message": f"Accept-set divergence across {mut['total']} mutations: lark_only={mut['lark_only']}, antlr_only={mut['antlr_only']}.",
        })
    if cons:
        f1 = cons.get("F1_keyword_gluing_discrepancies", [])
        if f1:
            findings.append({
                "severity": "warn",
                "code": "FZ11_KEYWORD_GLUING",
                "location": "constructive:F1",
                "message": f"Lark contextual lexer accepts {len(f1)} glued keyword probe(s) rejected by ANTLR: {[x['probe'] for x in f1]}",
            })
        f2 = cons.get("F2_unparse_roundtrip_amplification", {})
        for fe in ("lark", "antlr"):
            info = f2.get(fe, {})
            if info.get("direct_parse_ok") and not info.get("unparse_roundtrip_ok"):
                findings.append({
                    "severity": "warn",
                    "code": "FZ12_UNPARSE_RECURSION_DROP",
                    "location": f"constructive:F2:{fe}",
                    "message": f"{fe} parses {f2.get('chain_len')}-chain directly, but `unparse` round-trip fails ({info.get('error')}).",
                })
        if cons.get("F3_to_dict_bool_number_conflation"):
            findings.append({
                "severity": "warn",
                "code": "FZ13_TODICT_BOOL_NUM_CONFLATION",
                "location": "constructive:F3",
                "message": "`to_dict()` conflates BoolExpr(True) and NumberExpr(1.0) under Python `==`.",
            })

    has_err = any(f["severity"] == "error" for f in findings)
    has_warn = any(f["severity"] == "warn" for f in findings)
    ok = (not has_err) and (not strict or not has_warn)

    summary = {
        "corpus_files": len(corpus),
        "corpus_parity_ok": len(corpus) - len(corpus_bad),
        "mutations_total": mut["total"],
        "both_accept_same_ast": mut["both_accept_same_ast"],
        "both_accept_diff_ast": mut["both_accept_diff_ast"],
        "both_reject": mut["both_reject"],
        "lark_only": mut["lark_only"],
        "antlr_only": mut["antlr_only"],
        "f1_gluing_hits": len(cons.get("F1_keyword_gluing_discrepancies", [])),
        "f3_conflation": cons.get("F3_to_dict_bool_number_conflation"),
    }
    res = CommandResult(
        command="fuzz",
        ok=ok,
        exit_code=EXIT_OK if ok else EXIT_GATE_FAIL,
        summary=summary,
        findings=findings,
        data=res_data,
    )
    lines = [
        f"Dual-frontend fuzzing ({len(corpus)} corpus files, {mut['total']} mutations, seed={seed})",
        f"  Corpus parity: {summary['corpus_parity_ok']}/{summary['corpus_files']} identical AST",
        f"  Mutations:     same_ast={mut['both_accept_same_ast']}  both_reject={mut['both_reject']}  "
        f"lark_only={mut['lark_only']}  antlr_only={mut['antlr_only']}  diff_ast={mut['both_accept_diff_ast']}",
    ]
    for f in findings:
        lines.append(f"  [{f['severity'].upper()}] {f['code']}: {f['message']}")
    return emit(res, as_json, lines)
