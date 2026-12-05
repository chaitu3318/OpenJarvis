"""Scrubber: strip personal data from skills before they are shared (fork).

Ported from SageAI's ``core/common_knowledge.py`` (``PII_PATTERNS`` and
``scrub_and_validate``), widened with OpenJarvis's credential patterns and a
few more common token formats. Used by ``jarvis skill export``.

Each finding is replaced with ``[REDACTED_<LABEL>]``. Home-directory paths
keep their shape (``/home/[REDACTED_USER]/project``) so a skill's steps still
read sensibly.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Pattern, Tuple, Union

Replacement = Union[str, Callable[["re.Match[str]"], str]]


def _luhn_ok(digits: str) -> bool:
    nums = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(nums) <= 19:
        return False
    total = 0
    for i, n in enumerate(reversed(nums)):
        if i % 2:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


# (label, pattern, replacement). Order matters: secrets before generic shapes.
PII_PATTERNS: List[Tuple[str, Pattern[str], Replacement]] = [
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.S,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "api_token",
        re.compile(
            r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}"
            r"|gh[pousr]_[A-Za-z0-9]{20,}"
            r"|github_pat_[A-Za-z0-9_]{20,}"
            r"|AIza[0-9A-Za-z_-]{25,}"
            r"|ya29\.[0-9A-Za-z_-]{20,}"
            r"|xox[abprs]-[0-9A-Za-z-]{10,}"
            r"|AKIA[0-9A-Z]{16}"
            r"|hf_[A-Za-z0-9]{20,})"
        ),
        "[REDACTED_API_TOKEN]",
    ),
    (
        "bearer_token",
        re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{16,}"),
        "Bearer [REDACTED_TOKEN]",
    ),
    (
        "secret_assignment",
        re.compile(
            r"(?i)\b((?:api[_-]?key|secret|password|passwd|token)\s*[:=]\s*)"
            r"(['\"]?)[^\s'\"]{6,}\2"
        ),
        lambda m: f"{m.group(1)}{m.group(2)}[REDACTED_SECRET]{m.group(2)}",
    ),
    (
        "email",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "[REDACTED_EMAIL]",
    ),
    (
        "ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        "credit_card",
        re.compile(r"\b(?:\d[ -]?){13,19}\b"),
        lambda m: "[REDACTED_CREDIT_CARD]" if _luhn_ok(m.group(0)) else m.group(0),
    ),
    (
        "phone",
        re.compile(
            r"(?<![\w.])(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"
            r"|(?<![\w.])\+\d{10,15}\b"
        ),
        "[REDACTED_PHONE]",
    ),
    (
        "windows_user_path",
        re.compile(r"([A-Za-z]:\\Users\\)[^\\\s\"']+", re.IGNORECASE),
        lambda m: f"{m.group(1)}[REDACTED_USER]",
    ),
    (
        "unix_home_path",
        re.compile(r"(/home/|/Users/)(?!\[REDACTED)[A-Za-z0-9_.-]+"),
        lambda m: f"{m.group(1)}[REDACTED_USER]",
    ),
]


@dataclass
class ScrubResult:
    text: str
    findings: Dict[str, int] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return not self.findings


def scrub(text: str) -> ScrubResult:
    """Redact personal data and secrets from *text*."""
    findings: Dict[str, int] = {}
    for label, pattern, repl in PII_PATTERNS:
        count = 0

        def _sub(m: "re.Match[str]", repl: Replacement = repl) -> str:
            nonlocal count
            out = repl(m) if callable(repl) else repl
            if out != m.group(0):
                count += 1
            return out

        text = pattern.sub(_sub, text)
        if count:
            findings[label] = findings.get(label, 0) + count
    return ScrubResult(text=text, findings=findings)


TEXT_SUFFIXES = {
    ".md",
    ".toml",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".py",
    ".sh",
    ".js",
    ".ts",
    ".csv",
    ".ini",
    ".cfg",
    "",
}


@dataclass
class ExportReport:
    output: Path
    files: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    findings: Dict[str, Dict[str, int]] = field(default_factory=dict)

    @property
    def total_findings(self) -> int:
        return sum(sum(f.values()) for f in self.findings.values())


class PIIFound(Exception):
    """Raised by strict export when personal data was found."""

    def __init__(self, findings: Dict[str, Dict[str, int]]) -> None:
        self.findings = findings
        labels = sorted({k for f in findings.values() for k in f})
        super().__init__(f"personal data found: {', '.join(labels)}")


def export_skill_dir(
    src: Path, output: Path, *, strict: bool = False, max_bytes: int = 2_000_000
) -> ExportReport:
    """Copy skill directory *src* to *output* (a dir, or a ``.zip``), scrubbed.

    Text files are scrubbed; binary or oversized files are left out (and
    listed in ``skipped``) because they can't be checked. Symlinks are never
    followed. With ``strict=True`` nothing is written if anything was found.
    """
    src = Path(src)
    output = Path(output)
    staged: Dict[str, str] = {}
    report = ExportReport(output=output)
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src).as_posix()
        if path.is_symlink() or any(p.startswith(".") for p in Path(rel).parts):
            report.skipped.append(rel)
            continue
        if path.is_dir():
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES or path.stat().st_size > max_bytes:
            report.skipped.append(rel)
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            report.skipped.append(rel)
            continue
        result = scrub(text)
        if result.findings:
            report.findings[rel] = result.findings
        staged[rel] = result.text
        report.files.append(rel)
    if strict and report.findings:
        raise PIIFound(report.findings)
    if output.suffix.lower() == ".zip":
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zf:
            for rel, text in staged.items():
                zf.writestr(f"{src.name}/{rel}", text)
    else:
        if output.exists():
            shutil.rmtree(output)
        for rel, text in staged.items():
            dest = output / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
    return report


__all__ = [
    "PII_PATTERNS",
    "ExportReport",
    "PIIFound",
    "ScrubResult",
    "export_skill_dir",
    "scrub",
]
