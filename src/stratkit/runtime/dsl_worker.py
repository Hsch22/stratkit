"""Worker running inside `strat-rl` (Python 3.12 with stratagemdsl).

Handles:
  - action="mpq_inspect": read t3Terrain.xml version from .SC2Map via StormLib/MPQ
  - action="mpq_fix":     patch t3Terrain.xml version (e.g. 115 -> 114) into a copy
  - action="fuzz":        dual-frontend (Lark vs ANTLR) random mutation + constructive F1/F2/F3 tests
"""
from __future__ import annotations

import json
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

MARKER = "STRATKIT_JSON:"


def _terrain_version(xml_bytes: bytes) -> str | None:
    text = xml_bytes.decode("utf-8-sig", errors="ignore")
    # Strip XML declaration (`<?xml version="1.0" ...?>`) before inspecting root element version
    body = re.sub(r"^\s*<\?xml\b[^>]*\?>", "", text, count=1)
    m = re.search(r"<[A-Za-z_][\w:.-]*\b[^>]*\bversion=\"([^\"]+)\"", body)
    return m.group(1) if m else None


def _patch_terrain_xml_version(xml_bytes: bytes, target_ver: str) -> bytes:
    """Patch root element version attribute while preserving any UTF-8 BOM and XML declaration."""
    has_bom = xml_bytes.startswith(b"\xef\xbb\xbf")
    text = xml_bytes.decode("utf-8-sig")
    decl_m = re.match(r"(\s*<\?xml\b[^>]*\?>)", text)
    prefix = decl_m.group(1) if decl_m else ""
    rest = text[len(prefix) :]
    patched_rest, n = re.subn(
        r'(<[A-Za-z_][\w:.-]*\b[^>]*\bversion=")([^"]+)(")',
        rf"\g<1>{target_ver}\g<3>",
        rest,
        count=1,
    )
    if n == 0:
        raise ValueError("Could not locate root element version attribute in t3Terrain.xml")
    patched_text = prefix + patched_rest
    return patched_text.encode("utf-8-sig" if has_bom else "utf-8")


def _mpq_inspect(payload: dict[str, Any]) -> dict[str, Any]:
    from stratagemdsl.packaging.mpq import open_archive

    results = []
    for raw_path in payload["maps"]:
        p = Path(raw_path).resolve()
        entry: dict[str, Any] = {"map": p.name, "path": str(p), "terrain_version": None, "error": None}
        try:
            arc = open_archive(p, readonly=True)
            try:
                data = arc.read("t3Terrain.xml")
                entry["terrain_version"] = _terrain_version(data)
            finally:
                arc.close()
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)
    return {"worker_ok": True, "maps": results}


def _mpq_fix(payload: dict[str, Any]) -> dict[str, Any]:
    from stratagemdsl.packaging.mpq import open_archive

    target_ver = str(payload.get("target_version", "114"))
    out_dir = Path(payload["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for raw_path in payload["maps"]:
        src = Path(raw_path).resolve()
        dst = out_dir / src.name
        row: dict[str, Any] = {
            "map": src.name,
            "src": str(src),
            "dst": str(dst),
            "before_version": None,
            "after_version": None,
            "patched": False,
            "error": None,
        }
        try:
            if dst == src:
                raise ValueError(f"Refusing to patch in place ({dst}); choose a different --out-dir.")
            shutil.copy2(src, dst)
            arc = open_archive(dst, readonly=False)
            try:
                data = arc.read("t3Terrain.xml")
                before = _terrain_version(data)
                row["before_version"] = before
                if before != target_ver:
                    patched_bytes = _patch_terrain_xml_version(data, target_ver)
                    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tf:
                        tf.write(patched_bytes)
                        tmp_xml = Path(tf.name)
                    try:
                        arc.add(tmp_xml, "t3Terrain.xml")
                    finally:
                        tmp_xml.unlink(missing_ok=True)
                    row["patched"] = True
            finally:
                arc.close()
            # Read back to verify
            ver_arc = open_archive(dst, readonly=True)
            try:
                row["after_version"] = _terrain_version(ver_arc.read("t3Terrain.xml"))
            finally:
                ver_arc.close()
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        results.append(row)
    return {"worker_ok": True, "maps": results}


def _ast_equal(a: Any, b: Any) -> bool:
    """Strict structural AST equality (distinguishing bool from float/int, avoiding True == 1.0)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_ast_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_ast_equal(x, y) for x, y in zip(a, b))
    return a == b


def _mutate_once(text: str, rng: random.Random) -> tuple[str, str]:
    alphabet = list("abcdefghijklmnopqrstuvwxyz0123456789_;{}[](),.:?!+-*/=<>\"' \t\r\n\f")
    if not text:
        return " ", "insert"
    op = rng.choice(["delete", "insert", "replace"])
    idx = rng.randrange(len(text))
    if op == "delete":
        return text[:idx] + text[idx + 1 :], "delete"
    ch = rng.choice(alphabet)
    if op == "insert":
        return text[:idx] + ch + text[idx:], "insert"
    return text[:idx] + ch + text[idx + 1 :], "replace"


def _run_fuzz(payload: dict[str, Any]) -> dict[str, Any]:
    from stratagemdsl.frontend import parse_source
    from stratagemdsl.frontend.unparse import unparse

    files = [Path(p).resolve() for p in payload["files"]]
    n_mutations = int(payload.get("n_mutations", 200))
    seed = int(payload.get("seed", 20261122))
    run_constructive = bool(payload.get("constructive", True))
    rng = random.Random(seed)

    corpus_results = []
    sources: list[tuple[str, str]] = []
    for p in files:
        txt = p.read_text(encoding="utf-8")
        sources.append((p.name, txt))
        lark_ok, antlr_ok, same = False, False, False
        lark_err, antlr_err = None, None
        ast_l = ast_a = None
        try:
            ast_l = parse_source(txt, frontend="lark")
            lark_ok = True
        except Exception as exc:
            lark_err = f"{type(exc).__name__}: {str(exc)[:160]}"
        try:
            ast_a = parse_source(txt, frontend="antlr")
            antlr_ok = True
        except Exception as exc:
            antlr_err = f"{type(exc).__name__}: {str(exc)[:160]}"
        if lark_ok and antlr_ok:
            same = _ast_equal(ast_l.to_dict(), ast_a.to_dict())
        corpus_results.append({
            "file": p.name,
            "lark_ok": lark_ok,
            "antlr_ok": antlr_ok,
            "same_ast": same,
            "lark_err": lark_err,
            "antlr_err": antlr_err,
        })

    # 1. Random single-char mutation differential test
    actual_mutations = max(0, n_mutations) if sources else 0
    mut_stats = {
        "total": actual_mutations,
        "both_accept_same_ast": 0,
        "both_accept_diff_ast": 0,
        "both_reject": 0,
        "lark_only": 0,
        "antlr_only": 0,
        "lark_only_samples": [],
        "antlr_only_samples": [],
        "diff_ast_samples": [],
    }
    for i in range(actual_mutations):
        fname, base_src = rng.choice(sources)
        mut_src, op = _mutate_once(base_src, rng)
        l_ast = a_ast = None
        l_ok = a_ok = False
        try:
            l_ast = parse_source(mut_src, frontend="lark")
            l_ok = True
        except Exception:
            pass
        try:
            a_ast = parse_source(mut_src, frontend="antlr")
            a_ok = True
        except Exception:
            pass
        if l_ok and a_ok:
            if _ast_equal(l_ast.to_dict(), a_ast.to_dict()):
                mut_stats["both_accept_same_ast"] += 1
            else:
                mut_stats["both_accept_diff_ast"] += 1
                if len(mut_stats["diff_ast_samples"]) < 5:
                    mut_stats["diff_ast_samples"].append({"id": i, "source": fname, "op": op})
        elif not l_ok and not a_ok:
            mut_stats["both_reject"] += 1
        elif l_ok and not a_ok:
            mut_stats["lark_only"] += 1
            if len(mut_stats["lark_only_samples"]) < 5:
                mut_stats["lark_only_samples"].append({"id": i, "source": fname, "op": op})
        else:
            mut_stats["antlr_only"] += 1
            if len(mut_stats["antlr_only_samples"]) < 5:
                mut_stats["antlr_only_samples"].append({"id": i, "source": fname, "op": op})

    # 2. Constructive red-team probes (F1 keyword gluing, F2 unparse round-trip depth, F3 Bool/Number to_dict conflation)
    constructive: dict[str, Any] = {}
    if run_constructive:
        hdr = "world { force a; region r; } intent { primary alive(a); success alive(a); failure not alive(a); }"
        ph_p = 'phase p { purpose "p"; }'
        ph_q = 'phase q { purpose "q"; }'
        # F1: Keyword gluing probes (ANTLR rejects, Lark contextual lexer may accept)
        gluing_probes = {
            "onenter": f"strategy T {{ {hdr} plan {{ start [p]; {ph_p} {ph_q} transition t: p -> q {{ onenter(a, r); }} }} }}",
            "priority10": f"strategy T {{ {hdr} plan {{ start [p]; {ph_p} {ph_q} transition t: p -> q {{ when alive(a); priority10; }} }} }}",
            "phasepb": f'strategy T {{ {hdr} plan {{ start [pb]; phasepb {{ purpose "p"; }} }} }}',
            "doparallel": f'strategy T {{ {hdr} plan {{ start [p]; phase p {{ purpose "p"; doparallel {{ move(a, r); }} }} }} }}',
            "a_andb": f"strategy T {{ {hdr} semantics {{ derive x = alive(a) andb; }} plan {{ start [p]; {ph_p} }} }}",
        }
        f1_hits = []
        for label, snippet in gluing_probes.items():
            l_ok = a_ok = False
            try:
                parse_source(snippet, frontend="lark")
                l_ok = True
            except Exception:
                pass
            try:
                parse_source(snippet, frontend="antlr")
                a_ok = True
            except Exception:
                pass
            if l_ok != a_ok:
                f1_hits.append({"probe": label, "lark_accept": l_ok, "antlr_accept": a_ok})

        # F2: unparse round-trip recursion amplification probe (and_chain of length 60)
        deep_expr = " and ".join(["true"] * 60)
        deep_src = f"strategy T {{ {hdr} semantics {{ derive d = {deep_expr}; }} plan {{ start [p]; {ph_p} }} }}"
        f2_report: dict[str, Any] = {"chain_len": 60}
        for fe in ("lark", "antlr"):
            direct_ok = rt_ok = False
            rt_err = None
            try:
                ast_obj = parse_source(deep_src, frontend=fe)
                direct_ok = True
                unparsed = unparse(ast_obj)
                try:
                    parse_source(unparsed, frontend=fe)
                    rt_ok = True
                except Exception as exc:
                    rt_err = f"{type(exc).__name__}: {str(exc)[:120]}"
            except Exception as exc:
                rt_err = f"direct:{type(exc).__name__}"
            f2_report[fe] = {"direct_parse_ok": direct_ok, "unparse_roundtrip_ok": rt_ok, "error": rt_err}

        # F3: to_dict() BoolExpr(True) == NumberExpr(1.0) Python equality conflation
        s_bool = f"strategy T {{ {hdr} semantics {{ derive x = true; }} plan {{ start [p]; {ph_p} }} }}"
        s_num = f"strategy T {{ {hdr} semantics {{ derive x = 1; }} plan {{ start [p]; {ph_p} }} }}"
        d_bool = parse_source(s_bool, frontend="lark").to_dict()
        d_num = parse_source(s_num, frontend="lark").to_dict()
        f3_conflated = (d_bool == d_num) and not _ast_equal(d_bool, d_num)

        constructive = {
            "F1_keyword_gluing_discrepancies": f1_hits,
            "F2_unparse_roundtrip_amplification": f2_report,
            "F3_to_dict_bool_number_conflation": f3_conflated,
        }

    return {
        "worker_ok": True,
        "corpus": corpus_results,
        "mutations": mut_stats,
        "constructive": constructive,
    }


def main() -> int:
    payload = json.loads(sys.stdin.read())
    action = payload["action"]
    try:
        if action == "mpq_inspect":
            res = _mpq_inspect(payload)
        elif action == "mpq_fix":
            res = _mpq_fix(payload)
        elif action == "fuzz":
            res = _run_fuzz(payload)
        else:
            raise ValueError(f"Unknown dsl_worker action: {action}")
        print(MARKER + json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(MARKER + json.dumps({"worker_ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
