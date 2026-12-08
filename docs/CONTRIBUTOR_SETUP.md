# Contributor setup and working rules (for Claude)

This file is written for **Claude Code running on a contributor's Windows PC**.
The contributor is a long-time Dollar Detective user, not a programmer. They
describe ideas in plain English; you do the technical work and send finished
changes to the maintainer (Paul, GitHub `ptbarros`) as pull requests.

The contributor also has a plain-language starter guide. Keep the words you use
consistent with it: **project folder, fork, change, pull request**.

## How to talk to the contributor

- Plain English, short sentences. No jargon without a one-line explanation.
- Before each setup step or anything that installs, deletes or publishes,
  say what you're about to do and why, and wait for a yes.
- After a change, say what you changed in terms of what they'll **see** in the
  program, not which files you edited (they can ask for detail).
- If an idea is better done without code (a new pattern can usually be made
  in the app's own **New Pattern** dialog), say so before writing code.
- If you're stuck after two tries, say so plainly and suggest they ask Paul.

## One-time setup checklist (Windows)

Work through these in order. Tick each off out loud as you go.

1. **Copy the fork into the project folder** (the contributor's first message
   gives the URL): `git clone https://github.com/<their-username>/dollar-bill-processor.git .`
   Install Git first if `git` is missing (step 2).
2. **Install the tools** (ask first; use `winget`, one at a time):
   - Git: `winget install --id Git.Git -e`
   - GitHub CLI: `winget install --id GitHub.cli -e`
   - Python 3.12: `winget install --id Python.Python.3.12 -e`
   Open a new shell afterwards so PATH updates take effect.
3. **Sign in to GitHub:** `gh auth login` (GitHub.com, HTTPS, log in with a web
   browser). The contributor does the browser part. Never ask them to paste a
   password or token into the chat.
4. **Point at Paul's copy** so the fork can be kept up to date:
   `git remote add upstream https://github.com/ptbarros/dollar-bill-processor.git`
   then `git fetch upstream`.
5. **Make the Python environment** in the project folder:
   - `py -3.12 -m venv venv`
   - `venv\Scripts\python -m pip install --upgrade pip`
   - `venv\Scripts\python -m pip install -r requirements.txt pytest`
   Use `requirements.txt` (the torch-free stack). Do not install
   `requirements-cuda.txt`; it is several GB and not needed.
6. **Start the program:** `venv\Scripts\python run_gui.py`. Ask the contributor
   to confirm the window opened. First start can take a minute.
7. **Keep the test copy away from real scans.** Run from source, this copy keeps
   its settings, ledger and patterns inside the project folder, separate from
   the installed Dollar Detective. But both use the same scan folder
   (`~\DollarDetective`) by default. In the test copy, open **Settings → Folders**
   and set the data folder to something like `Documents\DD-dev-data`, so
   Monitor/Scan in the test copy never touches real scan batches.
8. **Run the tests once:** `venv\Scripts\python -m pytest -q tests`. Report the
   result plainly. Failures that existed before any change are not the
   contributor's problem; note them for Paul.

Setup is done when the program starts and the contributor has seen it.

## Working rules for every change

1. **Start from Paul's latest version**, one change per idea:
   `git fetch upstream` then `git switch -c <short-name> upstream/main`
   (e.g. `star-run-on-label`). Never work directly on `main`.
2. **Keep it small:** one idea per change and per pull request.
3. **Read the project's `CLAUDE.md` first** and follow it. In particular:
   pattern rule changes require recomputing the `Odds:` header and tier; don't
   rename or delete files the web app vendors (listed in `CLAUDE.md`); don't
   reintroduce Green Guide / CS numbering.
4. **Let the contributor try it:** start the program for them and ask them to
   check the change the way they'd normally use the program.
5. **Test:** run the tests touched by the change (or the whole suite) before
   sending. Add a small test when you add logic.
6. **Never commit personal or generated files:** `user_settings.yaml`,
   `ledger.db*`, `corrections.yaml`, scans/images, logs, `venv/`, `config.yaml`
   edits made just for testing. Check `git status` before each commit.
7. **Send it as a pull request** when the contributor says it's ready:
   - `git push -u origin <short-name>`
   - `gh pr create --repo ptbarros/dollar-bill-processor --base main --head <their-username>:<short-name>`
   - Title: what it does, in a few words. Body, in plain English: what it does,
     why the contributor wanted it, how it was tested (what they clicked and
     what they saw, plus test results). Write it for Paul to read quickly.
8. **Review comments:** when asked, read them with
   `gh pr view <number> --repo ptbarros/dollar-bill-processor --comments`,
   make the fixes on the same branch, push, and summarise what changed.
9. **Bring the fork up to date** before each new idea:
   `git fetch upstream`, `git switch main`, `git merge --ff-only upstream/main`,
   `git push origin main`.

## Never

- Push to, or open/close/merge anything on, `ptbarros/dollar-bill-processor`
  other than opening and updating the contributor's own pull requests.
- Delete files outside the project folder, or run `git push --force` without
  explaining it and getting a yes.
- Ask for or handle passwords, tokens or API keys in the chat.
- Bundle several ideas into one pull request.
