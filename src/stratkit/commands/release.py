"""`stratkit release`: Submission hygiene gate + LaTeX verify + cross-platform UTF-8 zip builder."""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

from stratkit.output import EXIT_ERROR, EXIT_GATE_FAIL, EXIT_OK, CommandResult, emit

DEFAULT_FORBIDDEN_PATTERNS = [
    r"/mnt/",
    r"/root/",
    r"/Users/[A-Za-z0-9_.-]+/",
    r"C:\\Users\\",
]

TEXT_EXTS = frozenset({
    ".md", ".tex", ".py", ".sh", ".yaml", ".yml", ".json", ".txt", ".strat",
    ".lark", ".g4", ".csv", ".tsv", ".html", ".bib", ".toml", ".ini", ".cfg", ".log",
})


def _scan_hygiene(root: Path, extra_forbid: list[str], ignore_junk: bool) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    patterns = list(DEFAULT_FORBIDDEN_PATTERNS) + list(extra_forbid)
    rx = re.compile("|".join(f"(?:{p})" for p in patterns))

    for dirpath, dirnames, filenames in os.walk(root):
        if "__MACOSX" in dirnames:
            findings.append({
                "severity": "warn" if ignore_junk else "error",
                "code": "R001_MACOSX_DIR",
                "location": str(Path(dirpath, "__MACOSX").relative_to(root)),
                "message": "Found __MACOSX metadata directory (excluded from zip).",
            })
            dirnames.remove("__MACOSX")
        for fn in filenames:
            full = Path(dirpath) / fn
            rel = str(full.relative_to(root))
            if fn == ".DS_Store":
                findings.append({
                    "severity": "warn" if ignore_junk else "error",
                    "code": "R002_DS_STORE",
                    "location": rel,
                    "message": "Found .DS_Store file (excluded from zip).",
                })
                continue
            if re.search(r" \d+\.[A-Za-z0-9]+$", fn) or fn.endswith(".icloud"):
                findings.append({
                    "severity": "error",
                    "code": "R003_SYNC_CONFLICT",
                    "location": rel,
                    "message": f"Possible cloud-sync duplicate or placeholder file: `{fn}`.",
                })
                continue
            if full.suffix.lower() in TEXT_EXTS or fn in ("Makefile", "Dockerfile", "README"):
                try:
                    text = full.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                m = rx.search(text)
                if m:
                    findings.append({
                        "severity": "error",
                        "code": "R004_MACHINE_PATH_LEAK",
                        "location": rel,
                        "message": f"Forbidden/machine-specific pattern matched: `{m.group(0)}`.",
                    })
    return findings


def _check_latex(tex_file: Path) -> list[dict[str, Any]]:
    if not tex_file.is_file():
        return [{
            "severity": "error",
            "code": "R009_TEX_NOT_FOUND",
            "location": str(tex_file),
            "message": f"LaTeX entrypoint not found: {tex_file}",
        }]
    xelatex = shutil.which("xelatex")
    if not xelatex:
        return [{
            "severity": "error",
            "code": "R010_NO_XELATEX",
            "location": str(tex_file),
            "message": "`xelatex` not found in PATH for --check-latex.",
        }]
    findings = []
    with tempfile.TemporaryDirectory(prefix="stratkit_tex_") as tmp:
        tmp_dir = Path(tmp)
        shutil.copytree(tex_file.parent, tmp_dir / "src", dirs_exist_ok=True)
        work = tmp_dir / "src"
        for pass_i in range(1, 4):
            p = subprocess.run(
                [xelatex, "-interaction=nonstopmode", "-halt-on-error", tex_file.name],
                cwd=str(work),
                capture_output=True,
                text=True,
            )
            if p.returncode != 0:
                findings.append({
                    "severity": "error",
                    "code": "R011_LATEX_COMPILE_FAIL",
                    "location": tex_file.name,
                    "message": f"XeLaTeX failed on pass {pass_i}: {(p.stdout or p.stderr)[-400:]}",
                })
                return findings
        log_text = (work / f"{tex_file.stem}.log").read_text(encoding="utf-8", errors="ignore")
        warns = [l.strip() for l in log_text.splitlines() if re.search(r"Warning:|Overfull \\hbox|Underfull \\hbox|Missing character", l)]
        if warns:
            findings.append({
                "severity": "warn",
                "code": "R012_LATEX_WARNINGS",
                "location": tex_file.name,
                "message": f"{len(warns)} LaTeX warning(s), first: {warns[0][:140]}",
            })
    return findings


def _build_utf8_zip(src_dir: Path, dst_zip: Path) -> dict[str, Any]:
    src_resolved = src_dir.resolve()
    dst_resolved = dst_zip.resolve()
    if dst_resolved == src_resolved or src_resolved in dst_resolved.parents:
        raise ValueError(f"Output zip ({dst_resolved}) must be placed outside the target directory ({src_resolved}).")
    parent = src_resolved.parent
    dst_resolved.parent.mkdir(parents=True, exist_ok=True)
    if dst_resolved.exists():
        dst_resolved.unlink()

    dir_count = 0
    file_count = 0
    with zipfile.ZipFile(dst_resolved, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, dirs, files in os.walk(src_resolved):
            dirs[:] = sorted(d for d in dirs if d != "__MACOSX")
            files = sorted(f for f in files if f != ".DS_Store" and not f.endswith(".icloud"))

            rel_dir = Path(root).relative_to(parent).as_posix() + "/"
            st = os.stat(root)
            dt = time.localtime(st.st_mtime)[:6]
            dt = (max(dt[0], 1980), *dt[1:])
            zi = zipfile.ZipInfo(rel_dir, date_time=dt)
            zi.external_attr = (stat.S_IFDIR | (st.st_mode & 0o777)) << 16 | 0x10
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, b"")
            dir_count += 1

            for fn in files:
                full = Path(root) / fn
                rel_file = full.relative_to(parent).as_posix()
                st = os.stat(full)
                dt = time.localtime(st.st_mtime)[:6]
                dt = (max(dt[0], 1980), *dt[1:])
                zi = zipfile.ZipInfo(rel_file, date_time=dt)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = (stat.S_IFREG | (st.st_mode & 0o777)) << 16
                with open(full, "rb") as src_fh, zf.open(zi, "w") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
                file_count += 1

    with zipfile.ZipFile(dst_resolved, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC verification failed at entry: {bad}")
        infos = zf.infolist()
        non_ascii = [i for i in infos if not i.filename.isascii()]
        utf8_ok = sum(1 for i in non_ascii if i.flag_bits & 0x800)

    return {
        "zip_path": str(dst_resolved),
        "bytes": dst_resolved.stat().st_size,
        "dirs": dir_count,
        "files": file_count,
        "entries": dir_count + file_count,
        "non_ascii_entries": len(non_ascii),
        "utf8_flagged": utf8_ok,
    }


def run_release(
    target_dir: Path,
    output_zip: Path | None,
    forbid_patterns: list[str],
    check_latex: Path | None,
    ignore_junk: bool,
    as_json: bool,
) -> int:
    root = target_dir.resolve()
    if not root.is_dir():
        return emit(CommandResult(command="release", ok=False, exit_code=EXIT_ERROR, error=f"Not a directory: {root}"), as_json)

    try:
        findings = _scan_hygiene(root, forbid_patterns, ignore_junk=ignore_junk)
    except re.error as exc:
        return emit(CommandResult(command="release", ok=False, exit_code=EXIT_ERROR, error=f"Invalid --forbid regex: {exc}"), as_json)
    if check_latex:
        findings.extend(_check_latex(check_latex.resolve()))

    has_errors = any(f["severity"] == "error" for f in findings)
    zip_info = None
    artifacts: dict[str, Any] = {}

    if not has_errors and output_zip is not None:
        try:
            zip_info = _build_utf8_zip(root, output_zip.resolve())
            artifacts["zip"] = zip_info["zip_path"]
        except Exception as exc:
            return emit(CommandResult(command="release", ok=False, exit_code=EXIT_ERROR, error=str(exc)), as_json)

    res = CommandResult(
        command="release",
        ok=not has_errors,
        exit_code=EXIT_OK if not has_errors else EXIT_GATE_FAIL,
        summary={
            "directory": str(root),
            "errors": sum(1 for f in findings if f["severity"] == "error"),
            "warnings": sum(1 for f in findings if f["severity"] == "warn"),
            "zip": zip_info,
        },
        findings=findings,
        artifacts=artifacts,
    )
    lines = [
        f"Release audit [{'PASS' if not has_errors else 'FAIL'}]: {root}",
        f"  Errors: {res.summary['errors']} | Warnings: {res.summary['warnings']}",
    ]
    for f in findings:
        lines.append(f"  [{f['severity'].upper()}] {f['code']} @ {f['location']}: {f['message']}")
    if zip_info:
        lines.append(
            f"  Packed UTF-8 ZIP: {zip_info['zip_path']} "
            f"({zip_info['bytes']:,} bytes, {zip_info['files']} files, UTF-8 flag {zip_info['utf8_flagged']}/{zip_info['non_ascii_entries']})"
        )
    return emit(res, as_json, lines)
