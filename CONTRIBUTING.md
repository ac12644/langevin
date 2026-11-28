# Contributing to Langevin

Thanks for helping. Langevin turns a plain-English request into a planned, run, analysed and verified molecular dynamics simulation. Contributions from chemists, physicists and software people are all welcome.

## Where to start

- Browse issues labelled [`good first issue`](../../issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or [`help wanted`](../../issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).
- The [milestones in the README](README.md#milestones) show where the project is going.
- Not sure where something fits? Open an issue and ask before writing a lot of code.

## Set up

You need [pixi](https://pixi.sh). The environment is pinned in `pixi.lock`; it currently targets macOS on Apple Silicon, and adding Linux is an open issue.

```bash
git clone https://github.com/ac12644/langevin.git
cd langevin
pixi install                        # simulation environment (~2 GB)
cp .env.example .env                # optional: add ANTHROPIC_API_KEY
pixi run serve                      # open the printed link
```

No API key? It still runs, with a rule-based planner and a template report.

## Before you open a pull request

```bash
pixi run test                       # unit tests must pass
pixi run python checks/phase0.py    # environment check must pass
```

Also:
- Add or update a test for any logic you change (a small `test_*` in `backend/tests/` is enough).
- Keep the change focused: one fix or feature per pull request.
- Describe what you changed and how you checked it. For science changes, include a run or a reference value.

## Ground rules

These keep results trustworthy. Pull requests that break them won't be merged.

1. **A model never decides whether a simulation is valid.** Validity checks are code in `gates.py`, `plan.py` or `interface.py`, graded by severity. An LLM may plan and write; it may not judge.
2. **Every number in a report comes from code.** Reports may only quote metrics computed from run files; the evidence check rejects anything else. Literature values need a citation.
3. **Thresholds need a basis.** A new check threshold either cites a source, is calibrated on reference runs (`checks/calibrate.py`), or is marked as an estimate with "(E)".
4. **Dependencies come from conda-forge** and must be available on every platform we plan to support. Avoid AmberTools, `openmmforcefields` and Packmol, which lack Windows builds.
5. **Don't commit secrets or run data.** `.env` and `workspace/` are git-ignored; keep them that way.

## Where things live

| Want to... | Look in |
|---|---|
| Add a study type or plan field | `backend/langevin/plan.py`, `llm.py` (planner prompt) |
| Add a surfactant | `SURFACTANTS` in `backend/langevin/interface.py` |
| Add an analysis metric | `analysis.py` (proteins) or `interface.py` (interfaces) |
| Add or change a check | `gates.py`, `plan.py` (static checks), `interface.py` |
| Change the run itself | `sim.py` (shipped as-is to remote machines; keep it standard-library + OpenMM + NumPy) |
| Change the UI | `frontend/index.html` |

## Reporting bugs and ideas

Use the issue templates: **Bug report** for something broken, **New simulation type** to propose science Langevin should support.

## License

By contributing, you agree your contributions are licensed under the [MIT License](LICENSE).
