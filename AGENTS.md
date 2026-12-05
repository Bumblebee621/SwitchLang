# AGENTS.md

Instructions for AI coding agents working in the **SwitchLang** repository.

## Project Overview

SwitchLang is a low-latency, real-time keyboard layout auto-switcher (English US ↔ Hebrew SI-1452) for Windows and Linux. It runs in the system tray (PyQt6), intercepts physical keystrokes, scores partial and completed words against MARISA-trie character quadgram models (`en`, `he`, and technical Stack Overflow `so`), and automatically erases, switches OS layout, and reinjects mistyped text.

## Repository Layout

- `main.py` — Application entry point, config loading, tray & hook startup.
- `core/` — Core runtime logic:
  - `hooks.py` — Keystroke buffering, mid-word (`K=2` / `FAST_SWITCH_MARGIN`) and delimiter evaluation, context-resumption events (CRE).
  - `engine.py` — Two-tier scoring pipeline (`collisions.json` exclusion → quadgram scoring, evidence accumulation, `FAST_SWITCH_MARGIN`).
  - `quadgram.py` — MARISA-trie n-gram loader and scorer (`marisa_trie`).
  - `sensitivity.py` — Adaptive threshold (`delta`, exponential decay `alpha`).
  - `keymap.py` — EN↔HE virtual-key tables and shadow translation (`VK_TO_CHARS`, `VK_TO_CHARS_SHIFT`, `shadow`).
  - `switcher.py` — Async erase, OS layout switch, and keystroke reinjection with focus-change cancellation.
  - `osapi.py`, `os_windows.py`, `os_linux.py`, `os_macos.py` — Platform abstraction layer (evdev/uinput on Linux, Win32 on Windows).
  - `desktop_hyprland.py`, `desktop_gnome.py`, `desktop_x11.py`, `input_context.py` — Per-desktop active window & layout tracking.
  - `blacklist.py`, `startup.py`, `updater.py` — App blacklist, autostart, update checks.
- `ui/` — PyQt6 system tray, settings dialog, OSD overlay, stylesheet.
- `data/` — Shipped models (`*_quadgrams.{marisa,meta.json}`, `collisions.json`), icons, and Git LFS-tracked training corpora (`en_corpus.txt`, `he_corpus.txt`).
- `scripts/` — Offline corpus downloading, cleaning/dedup, site blacklisting, and model building (`download_corpora.py`, `clean_corpus.py`, `top_sites.py`, `build_quadgrams.py`, `build_so_quadgrams.py`, `build_collisions.py`).
- `evaluation/` — Offline evaluation harness (`benchmark.py`), leak-free corpus A/B tools (`corpus_ab.py`, `build_v1_blacklist.py`), historical comparisons, and `EXPERIMENTS.md`.
- `tests/` — Automated unit and regression tests (`pytest` / `unittest`).
- `pyproject.toml`, `uv.lock` — `uv` project metadata, dependency groups (`dev`, `build`, `data`), pytest config, and lockfile.
- `nix/`, `flake.nix`, `default.nix`, `installers/`, `SwitchLang.spec` — Nix/NixOS package + module, Linux tarball installer, Windows Inno Setup / PyInstaller packaging.

## Setup, Build & Test Commands

```bash
# Sync runtime + dev/test/build/data dependencies (uses uv.lock)
uv sync

# Sync runtime dependencies only (or runtime + PyInstaller)
uv sync --no-dev
uv sync --no-dev --group build

# Run the full test suite
uv run pytest

# Run a single test file
uv run pytest tests/test_hooks_on_key.py

# Run SwitchLang from source
uv run --no-dev python main.py

# Nix build, unit tests, and offscreen Qt smoke test (matches CI in .github/workflows/nix.yml)
nix flake check --print-build-logs

# Build standalone PyInstaller binary
uv run pyinstaller SwitchLang.spec
```

## Architecture & Runtime Invariants

- **OS abstraction**: Keep platform-specific input/window code behind `core/osapi.py` (`os_windows.py`, `os_linux.py`, `os_macos.py`). Every OS module must implement the interface verified by `tests/test_osapi.py`.
- **Fail-open keyboard hook**: Errors in keyboard callbacks must never swallow or lock out user input; unhandled input must pass through cleanly.
- **Per-window layout safety**: SwitchLang follows the OS active layout and never overrides per-window layout preferences. Focus/control changes clear typing buffers and cancel in-flight corrections rather than replaying queued keys into a new window.
- **Privacy**: Typed text stays in memory and is never sent over the network; it is only written locally when debug logging is explicitly enabled.
- **Keymap & hook parity**: `evaluation/benchmark.py` (`hook_words`, `TYPEABLE`) mirrors what `core/hooks.py` actually buffers from `core/keymap.py`. Keep them consistent when changing key tables or mid-word switching rules.

## Corpus & Model Pipeline Rules

- **Reproducibility & overwrite safety**: `data/en_corpus.txt` and `data/he_corpus.txt` are tracked with Git LFS. Download scripts (`scripts/download_corpora.py`, `scripts/download_stack_overflow_corpus_robust.py`) refuse to overwrite existing corpora unless `--force` is passed and write atomically via `.tmp` + `os.replace`. Do not re-enable silent auto-downloads in `scripts/build_quadgrams.py`.
- **Leak-free comparisons**: Never evaluate a model on lines it trained on. Use `evaluation/corpus_ab.py` (dedup-key holdout) or `--holdout-frac` with models built strictly without the held-out slice.
- **Read `evaluation/EXPERIMENTS.md` first**: Before proposing scoring or mode changes, check prior measurements there so already-tested ideas aren't re-derived.

## Benchmarking & Evaluation Guidelines

```bash
# Standard benchmark run (defaults to --mode technical)
uv run python evaluation/benchmark.py data/he_corpus.txt --lang he --holdout-frac 0.1 --max-flagged 50

# Head-to-head variant sweep (K:delta[:alpha][:noacc])
uv run python evaluation/benchmark.py data/en_corpus.txt --lang en --variants "k2:6:0.1,k2:5:0.1"
```

- **Compare FP quality, not just plain FP counts**: After running a benchmark, comparing plain FP numbers/rates alone is **not enough**. Always inspect the flagged false positives (use `--max-flagged` to review them) and compare the **quality** of what the model got wrong on:
  - Being wrong on **gibberish, junk tokens, random strings, or non-words** is completely fine.
  - Being wrong on **real words** is not acceptable and weighs far more heavily when judging whether a change is an improvement.
- **Check both languages**: Changes to English scoring (especially `technical` mode / SO model) directly impact Hebrew FP and FN because Hebrew shadow strings are Latin character sequences. Always evaluate both `en` and `he`.

## Conventions & Hygiene

- **Dependencies**: Manage Python packages with `uv add` / `uv remove` (or edit `pyproject.toml` and run `uv lock`) so `uv.lock` stays up to date. Keep runtime `dependencies` minimal and put test/build/corpus tooling in `[dependency-groups]`.
- **Tests**: Add or update focused unit tests in `tests/` for any behavioral change or bug fix, and run `uv run pytest` before finishing.
- **Nix tracking**: Nix flakes only see Git-tracked files; ensure any new source or asset file needed at runtime is committed and referenced in `SwitchLang.spec` if packaged.
- **Keep commits clean**: Do not commit large benchmark log dumps, local config files (`config.json`), or temporary corpus outputs (`data/corpus_ab/`).
- **Documentation**: Preserve existing comments/docstrings unrelated to your changes, and update `README.md` or `evaluation/EXPERIMENTS.md` when user-facing behavior or model findings change.
