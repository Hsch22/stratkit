"""Unified JSON / human-readable output envelope and exit code conventions.

Exit codes:
  0  PASS / command succeeded
  1  GATE FAIL / verification or audit finding failed
  2  ERROR / invalid arguments, missing dependency, parse/runtime error
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import Any

EXIT_OK = 0
EXIT_GATE_FAIL = 1
EXIT_ERROR = 2


@dataclass
class CommandResult:
    command: str
    ok: bool
    exit_code: int = EXIT_OK
    summary: dict[str, Any] = field(default_factory=dict)
    findings: list[dict[str, Any]] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)
    data: Any = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "stratkit.result.v1",
            "command": self.command,
            "ok": self.ok,
            "exit_code": self.exit_code,
            "summary": self.summary,
            "findings": self.findings,
            "artifacts": self.artifacts,
        }
        if self.data is not None:
            payload["data"] = self.data
        if self.error is not None:
            payload["error"] = self.error
        return payload


def emit(result: CommandResult, as_json: bool, human_lines: list[str] | None = None) -> int:
    if as_json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return result.exit_code
    if human_lines:
        for line in human_lines:
            print(line)
    elif result.error:
        print(f"ERROR [{result.command}]: {result.error}", file=sys.stderr)
    else:
        status = "PASS" if result.ok else "FAIL"
        print(f"[{status}] {result.command}: {json.dumps(result.summary, ensure_ascii=False)}")
        for f in result.findings:
            sev = f.get("severity", "INFO").upper()
            msg = f.get("message", "")
            loc = f.get("location", "")
            prefix = f"  [{sev}] {loc}: " if loc else f"  [{sev}] "
            print(f"{prefix}{msg}")
    return result.exit_code


def format_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    str_rows = [[str(c) for c in r] for r in rows]
    widths = [len(h) for h in headers]
    for r in str_rows:
        for i, cell in enumerate(r):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    out = [fmt.format(*headers), "  ".join("-" * w for w in widths)]
    for r in str_rows:
        padded = r + [""] * (len(widths) - len(r))
        out.append(fmt.format(*padded[: len(widths)]))
    return out
