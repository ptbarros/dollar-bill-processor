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
import ast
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
    "dollar_detective/resource_path.py",     # where user data lives
]

# Excerpts (section 5b): claims that rest on a few lines of a big file.
# ("func", path, name) takes a whole function, found with ast so line drift
# can't break it; ("around", path, regex, before, after) takes lines around
# the first match; ("grep", path, regex) takes every matching line.
EXCERPTS = [
    ("Startup update check (the one automatic connection) and its switch",
     ("around", "gui/main_window.py", r"check_updates_on_startup", 1, 2)),
    ("Star-note lookup: the web address it builds",
     ("func", "dollar_detective/star_notes.py", "online_lookup_url")),
    ("Star-note lookup: right-click menu item and the only openUrl in the results list",
     ("around", "gui/results_list.py", r"online = QAction\(label, self\)", 0, 16)),
    ("DataFile is loaded separately for every pattern (no sharing between patterns)",
     ("around", "dollar_detective/pattern_engine_v3.py", r"# Load external data file if specified", 0, 6)),
    ("Organize Folder confirmation", ("func", "gui/processing_panel.py", "trigger_organize")),
    ("File Strap confirmation", ("func", "gui/main_window.py", "_on_archive_requested")),
    ("File Strap general-folder guard", ("func", "gui/main_window.py", "_is_general_folder")),
    ("Backup dialog: keys checkbox off by default",
     ("around", "gui/backup_dialog.py", r"self\._keys = QCheckBox", 0, 5)),
    ("Settings AI 'Test' button payload", ("func", "gui/settings_dialog.py", "_test_anthropic")),
    ("DataFile containment", ("around", "dollar_detective/pattern_engine_v3.py",
                              r"Containment: a DataFile must live", 0, 14)),
    ("Startup hardware probe: the helper", ("func", "dollar_detective/system_info.py", "_run")),
    ("Startup hardware probe: every command it runs",
     ("grep", "dollar_detective/system_info.py", r"_run\(\[")),
    ("Dark-mode check: the commands", ("grep", "gui/theme_manager.py", r"\[\"(defaults|gsettings)\"")),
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
also contains facts computed from the repository (section 3), a scan of all its
code (section 4) and the source code the claims depend on (section 5).
Please audit the claims against the code, as a skeptic.

Rules:
- Use ONLY the code in this file as evidence. Do not trust section 2, the
  comments in the code, or anything you remember about this project.
- For EACH claim in section 2, answer TRUE, FALSE or CAN'T TELL FROM THIS FILE,
  and cite the file name and line number(s) you relied on. The person will
  check your citations, so never cite a line you did not read.
- Section 3 was computed by the script that built this file (license, commit
  authorship, model files, links in the Insights template). Treat it as
  evidence of the same standing as the code.
- Section 4 lists every line in the whole repository that matches risky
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

If this file looks cut off or you cannot see section 6, say so instead of
guessing.

How the person can confirm this file is genuine: it was built by the public
GitHub Actions run for release {version} and is attached to that release at
{repo}/releases . Section 6 lists a SHA-256 for every file in section 5; anyone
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

    def handle_starttag(self, tag, _attrs):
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


def facts(files: list[str]) -> str:
    """Section 3: things a claim rests on that aren't code (history, binaries)."""
    out = []
    lic = [l.strip() for l in (ROOT / "LICENSE").read_text(encoding="utf-8").splitlines()
           if l.strip()][:2] if "LICENSE" in files else ["(no LICENSE file)"]
    out.append("License (first lines of LICENSE): " + " / ".join(lic))

    if git("rev-parse", "--is-shallow-repository") == "true":
        out.append("Commit authorship: unavailable (built from a shallow clone).")
    else:
        bodies = git("log", "--format=%B%x00").split("\x00")
        bodies = [b for b in bodies if b.strip()]
        n_claude = sum(1 for b in bodies
                       if re.search(r"(?im)^co-authored-by:\s*claude", b))
        total = int(git("rev-list", "--count", "HEAD"))
        out.append(f"Commit authorship: {n_claude} of {total} commits "
                   f"({100 * n_claude / total:.0f}%) carry a 'Co-Authored-By: Claude' line "
                   f"(git log at this commit).")

    tpl = "gui/insights_template.html"
    if tpl in files:
        hits = [f"  {tpl}:{i}: {l.strip()[:120]}" for i, l in enumerate(
            (ROOT / tpl).read_text(encoding="utf-8").splitlines(), 1)
            if re.search(r"https?://|src=[\"']//|href=[\"']//", l)]
        out.append(f"External links in the Insights report template ({tpl}): "
                   f"{len(hits)}" + ("\n" + "\n".join(hits) if hits else ""))

    out.append("Model files tracked in the repository (public):")
    for m in ("best.onnx", "best.pt"):
        if m in files:
            h = hashlib.sha256((ROOT / m).read_bytes()).hexdigest()
            out.append(f"  {m}: {(ROOT / m).stat().st_size:,} bytes, SHA-256 {h}")
    out.append("Every build file that mentions detector.bin or ships a model "
               "(*.spec, workflows):")
    for f in files:
        if f.endswith(".spec") or f.startswith(".github/workflows/"):
            for i, l in enumerate((ROOT / f).read_text(encoding="utf-8").splitlines(), 1):
                if re.search(r"detector\.bin|best\.(onnx|pt)", l):
                    out.append(f"  {f}:{i}: {l.strip()[:140]}")
    return "\n".join(out)


def excerpt(title: str, spec: tuple) -> str:
    kind, path = spec[0], spec[1]
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    if kind == "func":
        node = next((n for n in ast.walk(ast.parse("\n".join(lines)))
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and n.name == spec[2]), None)
        if node is None:
            sys.exit(f"audit pack: function {spec[2]} not found in {path}")
        start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno)
        lo, hi = start, node.end_lineno or node.lineno
    elif kind == "grep":
        rx = re.compile(spec[2])
        hits = [i for i, l in enumerate(lines, 1) if rx.search(l)]
        if not hits:
            sys.exit(f"audit pack: {spec[2]!r} not found in {path}")
        w = len(str(hits[-1]))
        body = "\n".join(f"{i:>{w}}| {lines[i - 1]}" for i in hits)
        return f"\n--- EXCERPT: {title} — {path}, every matching line ---\n{body}\n"
    else:
        rx = re.compile(spec[2])
        hit = next((i for i, l in enumerate(lines, 1) if rx.search(l)), None)
        if hit is None:
            sys.exit(f"audit pack: {spec[2]!r} not found in {path}")
        lo, hi = max(1, hit - spec[3]), min(len(lines), hit + spec[4])
    w = len(str(hi))
    body = "\n".join(f"{i:>{w}}| {lines[i - 1]}" for i in range(lo, hi + 1))
    return f"\n--- EXCERPT: {title} — {path} lines {lo}-{hi} ---\n{body}\n"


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

    out.append("\n" + "=" * 80 + "\nSECTION 3 — FACTS COMPUTED FROM THE REPOSITORY\n" + "=" * 80)
    out.append(facts(files))

    out.append("\n" + "=" * 80 + "\nSECTION 4 — SCAN OF THE WHOLE REPOSITORY\n" + "=" * 80)
    out.append(scan(files))

    out.append("\n" + "=" * 80 + "\nSECTION 5 — SECURITY-RELEVANT CODE\n" + "=" * 80)
    out.append("5a: whole files. 5b: excerpts from larger files. Everything else is "
               "left out to keep this upload small; section 4 shows every risky line in it.")
    for f in FULL_FILES:
        out.append(numbered(f))
    for title, spec in EXCERPTS:
        out.append(excerpt(title, spec))

    excerpt_files = sorted({spec[1] for _, spec in EXCERPTS} - set(FULL_FILES))
    out.append("=" * 80 + "\nSECTION 6 — FINGERPRINTS (SHA-256 of each file used in section 5)\n" + "=" * 80)
    for f in FULL_FILES + excerpt_files:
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
