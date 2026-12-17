#!/usr/bin/env python3
"""Build the "audit pack": one text file a user can drop into any AI chat to
check the claims on docs/verify.html against the real code.

Browser chat AIs usually cannot open a GitHub repository, so the pack carries
everything they need in one upload:

  1. instructions for the AI (the user only has to say "follow this file"),
  2. the claims, extracted as text from docs/verify.html,
  3. a scan of EVERY tracked code file for risky calls (network, processes,
     dynamic code, deletes, archive handling), so the AI can see nothing was
     left out of section 4,
  4. the security-relevant files in full, with line numbers,
  5. a SHA-256 for every file in section 4, plus the commit it came from.

The output depends only on the commit's files (no timestamps), so anyone can
re-run this script at the same tag and get a byte-identical pack.

Usage:  python tools/make_audit_pack.py [-o OUT] [--version vX.Y.Z]
Runs in CI on every release (.github/workflows/build.yml); the pack is
attached to the release as DollarDetective-audit-pack.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/ptbarros/dollar-bill-processor"

# Files included in full (section 4). Keep this to what the claims rest on;
# the pack has to stay small enough for a free-tier chat upload.
FULL_FILES = [
    "dollar_detective/pattern_sandbox.py",   # Lua sandbox
    "dollar_detective/updater.py",           # update check + download
    "gui/updater_ui.py",                     # what happens with the download
    "dollar_detective/send_report.py",       # Help -> Send to Paul
    "dollar_detective/ai_pattern_chat.py",   # AI chat payload
    "gui/ai_pattern_generator.py",           # AI generator payload
    "dollar_detective/backup_manager.py",    # backup restore containment
    "dollar_detective/pattern_bundle.py",    # .ddpat import containment
    "run_gui.py",                            # startup, telemetry switch
    "installer/DollarDetective.iss",         # Windows installer
    ".github/workflows/build.yml",           # how release builds are made
    "requirements.txt",                      # dependencies
]

# Section 3: patterns scanned in every tracked code file.
SCAN_EXTS = {".py", ".iss", ".yml", ".yaml", ".spec", ".ps1", ".sh", ".bat",
             ".cmd", ".js", ".html"}
SCAN_SKIP_PREFIXES = ("docs/", "tests/")
SCAN_SKIP_FILES = {"tools/make_audit_pack.py"}   # its own regexes would match
CATEGORIES = [
    ("Network connections and web links",
     r"urlopen|urllib|requests\.|http\.client|\bsocket\b|QNetwork|webbrowser|openUrl"
     r"|httpx|aiohttp|Invoke-WebRequest|\bwget\b|\bcurl\b|https?://"
     r"|\banthropic\b|\bopenai\b"),
    ("Telemetry and analytics",
     r"YOLO_OFFLINE|analytics|telemetry|sentry|posthog|mixpanel|gtag"),
    ("Starting other programs",
     r"subprocess|os\.system|os\.popen|Popen|startfile|QProcess|ShellExecute"),
    ("Running code built at run time / unsafe loading",
     r"\beval\(|(?<![.\w])exec\(|__import__|importlib|pickle|marshal|yaml\.load\b"
     r"|torch\.load|b64decode|LuaRuntime"),   # Qt's dialog.exec() is not code exec
    ("Deleting files",
     r"rmtree|os\.remove|\.unlink\(|os\.rmdir|send2trash"),
    ("Archives and path containment",
     r"ZipFile|extractall|tarfile|is_relative_to"),
]
APP_PREFIXES = ("dollar_detective/", "gui/", "patterns/", "installer/")
APP_FILES = {"run_gui.py", "crop_tool.py", "pyi_rth_cv2.py", "rthook_force_cuda.py",
             "DollarDetective.spec", "DollarDetective-cuda.spec", "crop_tool.spec"}

INSTRUCTIONS = """\
================================================================================
DOLLAR DETECTIVE AUDIT PACK — {version}  (commit {commit})
================================================================================

TO THE AI READING THIS FILE: the person who gave it to you is deciding whether
to install Dollar Detective, a free desktop app for checking dollar-bill serial
numbers. Its makers publish security and privacy claims (section 2). This file
also contains the actual source code those claims depend on (sections 3-4).
Please audit the claims against the code, as a skeptic.

Rules:
- Use ONLY the code in this file as evidence. Do not trust section 2, the
  comments in the code, or anything you remember about this project.
- For EACH claim in section 2, answer TRUE, FALSE or CAN'T TELL FROM THIS FILE,
  and cite the file name and line number(s) you relied on. The person will
  check your citations, so never cite a line you did not read.
- Section 3 lists every line in the whole repository that matches risky
  patterns. Use it to look for anything section 2 does NOT mention: a network
  connection, a deleted file, a started program. Files marked [dev] are
  developer tools that are not part of the installed app.
- Look hard at the Lua sandbox (dollar_detective/pattern_sandbox.py): could a
  downloaded pattern reach Python, files, the network or the OS, or change what
  other patterns see?
- Then list anything risky that the "Not fixed yet" part of section 2 fails to
  disclose.
- Finish with a plain-English verdict of 3-5 sentences for someone who is not a
  programmer.

If this file looks cut off or you cannot see section 4, say so instead of
guessing.

How the person can confirm this file is genuine: it was built by the public
GitHub Actions run for release {version} and is attached to that release at
{repo}/releases . Section 5 lists a SHA-256 for every file in section 4; anyone
can compare them with a copy of the repository at commit {commit}, or re-run
  python tools/make_audit_pack.py --version {version}
at that commit and get this exact file.
"""


class _Text(HTMLParser):
    """Turn docs/verify.html (already stripped of page chrome) into plain text."""
    BLOCK = {"p", "li", "tr", "h1", "h2", "h3", "div", "pre", "section", "br"}

    def __init__(self):
        super().__init__()
        self.out: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.out.append("\n")
        if tag in ("h1", "h2"):
            self.out.append("\n## ")
        elif tag == "h3":
            self.out.append("\n### ")
        elif tag == "li":
            self.out.append("- ")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_data(self, data):
        self.out.append(data)

    def text(self) -> str:
        t = "".join(self.out)
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r"\n[ \t]+", "\n", t)
        t = re.sub(r"\n{3,}", "\n\n", t)
        return t.strip()


def claims_text(html: str) -> str:
    # Drop the "ask your AI" section and page chrome before parsing; simpler
    # and more robust than tracking nesting in the parser.
    html = re.sub(r'<section[^>]*id="ask-your-ai".*?</section>', "", html, flags=re.S)
    html = re.sub(r"<(script|style|header|footer|nav)\b.*?</\1>", "", html, flags=re.S)
    p = _Text()
    p.feed(html)
    return p.text()


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()


def tracked_files() -> list[str]:
    return sorted(git("ls-files").splitlines())


def scan(files: list[str]) -> str:
    targets = [f for f in files
               if Path(f).suffix.lower() in SCAN_EXTS
               and not f.startswith(SCAN_SKIP_PREFIXES)
               and f not in SCAN_SKIP_FILES]
    parts = [f"Scanned {len(targets)} code files (every tracked .py/.iss/.yml/.spec/"
             f".ps1/.sh/.bat/.js/.html file except docs/ and tests/).\n"
             f"[app] = part of the installed app or its build; [dev] = developer "
             f"tool, not shipped.\n"]
    for title, pattern in CATEGORIES:
        rx = re.compile(pattern)
        hits = []
        for f in targets:
            try:
                lines = (ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            tag = "app" if (f.startswith(APP_PREFIXES) or f in APP_FILES
                            or f.startswith(".github/")) else "dev"
            for n, line in enumerate(lines, 1):
                if rx.search(line):
                    s = line.strip()
                    if len(s) > 160:
                        s = s[:157] + "..."
                    hits.append(f"[{tag}] {f}:{n}: {s}")
        parts.append(f"\n--- {title} ({len(hits)} lines) ---")
        parts.extend(hits or ["(none)"])
    return "\n".join(parts)


def numbered(path: str) -> str:
    lines = (ROOT / path).read_text(encoding="utf-8", errors="replace").splitlines()
    w = len(str(len(lines)))
    body = "\n".join(f"{i:>{w}}| {l}" for i, l in enumerate(lines, 1))
    return f"\n{'=' * 80}\nFILE: {path}  ({len(lines)} lines)\n{'=' * 80}\n{body}\n"


def build(version: str) -> str:
    commit = git("rev-parse", "HEAD")
    files = tracked_files()
    missing = [f for f in FULL_FILES if f not in files]
    if missing:
        sys.exit(f"audit pack: listed files are not tracked: {missing}")

    out = [INSTRUCTIONS.format(version=version, commit=commit, repo=REPO_URL)]

    out.append("\n" + "=" * 80 + "\nSECTION 2 — THE CLAIMS (text of docs/verify.html)\n" + "=" * 80)
    verify = ROOT / "docs" / "verify.html"
    out.append(claims_text(verify.read_text(encoding="utf-8")) if verify.exists()
               else "(docs/verify.html is not in this commit)")

    out.append("\n" + "=" * 80 + "\nSECTION 3 — SCAN OF THE WHOLE REPOSITORY\n" + "=" * 80)
    out.append(scan(files))

    out.append("\n" + "=" * 80 + "\nSECTION 4 — SECURITY-RELEVANT FILES IN FULL\n" + "=" * 80)
    out.append("Other files are not included to keep this upload small; section 3 "
               "shows every risky line in them.")
    for f in FULL_FILES:
        out.append(numbered(f))

    out.append("=" * 80 + "\nSECTION 5 — FINGERPRINTS (SHA-256 of each file in section 4)\n" + "=" * 80)
    for f in FULL_FILES:
        out.append(f"{hashlib.sha256((ROOT / f).read_bytes()).hexdigest()}  {f}")
    out.append("\nEND OF AUDIT PACK. If you can read this line, the file reached you complete.\n")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Build the Dollar Detective audit pack.")
    ap.add_argument("-o", "--output", default="DollarDetective-audit-pack.txt")
    ap.add_argument("--version", default=None,
                    help="release tag to print in the header (default: git describe)")
    a = ap.parse_args()
    version = a.version or git("describe", "--tags", "--always")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        print("WARNING: uncommitted changes; this pack will NOT match the commit "
              "it names (CI builds from a clean checkout):\n" + dirty, file=sys.stderr)
    text = build(version)
    Path(a.output).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {a.output}: {len(text):,} chars, ~{len(text) // 4:,} tokens")


if __name__ == "__main__":
    main()
