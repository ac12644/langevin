# Langevin

**Plain-English molecular dynamics you can verify.**

Describe a simulation in a sentence. Langevin plans it, builds the system, runs it with OpenMM, analyses the trajectory and writes a report. Code checks every number in the report, and every number links to the file it came from.

> "What surface pressure does an SDS monolayer give at the air-water interface at 45 Å² per molecule and 300 K?"
>
> → Surface tension 30.4 ± 2.6 mN/m, surface pressure 23.4 ± 3.3 mN/m against a matched pure-water control. 24 checks passed, 2 warnings, 0 failed.

![Langevin walkthrough: type a request, approve the plan and the prepared structure, watch the run live, then read the evidence-checked report](docs/demo.gif)

▶ [Watch the full walkthrough as video (MP4, 1 min 54 s, with captions)](docs/demo.mp4)

---

## How it works

### Architecture

```mermaid
flowchart TB
    subgraph UI["Browser (index.html)"]
        direction LR
        U1["Chat and approval cards"]
        U2["Live charts (uPlot)"]
        U3["3D trajectory viewer (Mol*)"]
        U4["Checks, report, files, studies"]
    end

    subgraph SRV["Server (FastAPI)"]
        direction LR
        API["REST API + live events (SSE)"] --> PIPE["One pipeline thread per run (pipeline.py)"]
    end

    CL["Claude API<br/>drafts plans, writes report prose"]
    PDB["RCSB PDB<br/>protein structures"]

    subgraph CODE["Code only"]
        direction LR
        PL["plan.py<br/>plan schema and checks"]
        GA["gates.py<br/>system, run, statistics checks"]
        IF["interface.py<br/>slabs, monolayers, surface tension"]
        AN["analysis.py<br/>protein analysis"]
        RP["report.py<br/>evidence check, methods text"]
        RE["replicas.py<br/>studies, error bars"]
    end

    subgraph SIM["Simulation"]
        direction LR
        MM["OpenMM on this Mac (OpenCL)"]
        SSH["or a GPU host over ssh"]
    end

    DB[("SQLite<br/>runs, events, approvals, studies,<br/>hash-chained audit log")]
    FS[("Run folders<br/>structures, trajectory, metrics, report;<br/>every file hashed")]

    UI <-->|"HTTP + SSE"| SRV
    PIPE -->|"request, metrics"| CL
    PIPE -->|"fetch"| PDB
    PIPE --> CODE
    PIPE -->|"approved job"| SIM
    SIM -->|"progress, trajectory"| FS
    CODE --> FS
    PIPE --> DB
```

The model only ever drafts text: the plan and the report prose. Everything that decides whether a result stands is code.

### The run, step by step

```mermaid
flowchart TD
    Q(["Researcher types a request in plain English"]) --> P["Claude drafts a study plan<br/>(rule-based planner without an API key)"]
    P -.->|"request unclear"| ASK["Claude asks the researcher a question"]
    ASK --> P
    P --> C1{"Plan checks (code)<br/>parameter ranges, time step vs constraints,<br/>box vs cutoff, sampling, compute budget"}
    C1 -->|"fail"| ASK
    C1 -->|"pass"| A1{{"Researcher reviews the plan<br/>approve, edit or reject"}}
    A1 -->|"edit"| C1
    A1 -->|"reject"| X1(["Run stopped"])
    A1 -->|"approve"| B["Build the system<br/>protein: fetch PDB, repair, protonate, solvate, add ions<br/>interface: water slab, surfactant monolayers, counter-ions"]
    B --> C2{"System checks (code)<br/>net charge, box vs cutoff"}
    C2 -->|"fail"| X2(["Nothing is run"])
    C2 -->|"pass"| A2{{"Researcher reviews the built system<br/>3D view and a list of every change made"}}
    A2 -->|"reject"| X1
    A2 -->|"approve"| QU["Queue: one simulation at a time"]
    QU --> RUN["OpenMM job, local or over ssh<br/>minimise, heat (NVT), equilibrate (NPT; NVT for slabs), production<br/>live charts while it runs"]
    RUN --> C3{"Run checks (code)<br/>stability, configuration matches plan, minimisation,<br/>temperature, density, barostat, energy drift"}
    C3 -->|"fail"| W(["Results withheld<br/>files kept for inspection"])
    C3 -->|"pass"| AN["Analyse the trajectory<br/>protein: RMSD, RMSF, Rg, native contacts, DSSP, H-bonds<br/>interface: surface tension, surface pressure vs a matched water control"]
    AN --> C4{"Physical checks (code)<br/>slab density, surface tension > 0,<br/>forward vs backward estimate, monolayer intact"}
    C4 -->|"fail"| W
    C4 -->|"pass"| C5["Statistics checks (code)<br/>effective samples, number of replicas<br/>(warn, never silently pass)"]
    C5 --> R["Claude writes the report<br/>numbers only as tokens naming a computed metric"]
    R --> C6{"Evidence check (code)<br/>every number traced to a metric"}
    C6 -->|"fail, first time"| R
    C6 -->|"fail again"| T["Report from a code-written template"]
    R -.->|"Claude unreachable or declines"| T
    C6 -->|"pass"| D(["Report ready<br/>each number links to its source file and SHA-256 hash<br/>Methods text written by code, Download all as a zip"])
    T --> D
    D --> S["Studies: runs that differ only in seed form a point;<br/>error bars from the spread between them"]
```

**Ground rule:** a language model never decides whether a simulation is valid. The checks are code, they are graded by severity, and a failed check withholds the results.

## What it can simulate

| Study | Example request | What you get |
|---|---|---|
| **Proteins in water** | "Simulate Trp-cage (1L2Y) at 300 K for 50 ps and tell me how stable the fold is" | RMSD, RMSF, radius of gyration, native contacts (Q), secondary structure, H-bonds |
| **Air-water interfaces** | "Surface tension of pure water at 300 K" | Surface tension (test-area method), density profile |
| **Surfactant monolayers** (SDS, DPC, LDAO) | "Surface pressure of SDS at 45 Å² per molecule" | Surface pressure against a matched water control, tail tilt, layer separation, desorption |

Other features:
- **Replicas.** One click runs ×3 with new random seeds. Error bars then come from the spread between runs, not from a single trajectory.
- **Queue.** Runs wait their turn. Identical replicas skip re-approval.
- **Remote runs.** Long jobs can go over ssh to a GPU machine.
- **Audit trail.** Every step is logged in a hash-chained, tamper-evident record.
- **3D viewer.** Watch the trajectory in the browser.

## Quick start

Needs macOS on Apple Silicon and [pixi](https://pixi.sh).

```bash
pixi install                    # the simulation environment (~2 GB)
cp .env.example .env            # then add your ANTHROPIC_API_KEY
pixi run serve                  # prints a link: open it in your browser
```

Without an API key it still works, using a simple rule-based planner and a template report.

```bash
pixi run test                       # unit tests
pixi run python checks/phase0.py    # environment check
pixi run python checks/calibrate.py # check thresholds against finished runs
```

## Settings

Set in `.env` or the shell.

| Variable | Purpose | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude for planning and reports | none (rule-based planner) |
| `LANGEVIN_MODEL` | Claude model | `claude-sonnet-5-5` |
| `LANGEVIN_PORT` / `LANGEVIN_TOKEN` | Server port and login token | random |
| `LANGEVIN_WORKSPACE` | Where runs and the database live | `./workspace` |
| `LANGEVIN_REMOTE_HOST` | ssh host for remote runs (unset = local) | local |
| `LANGEVIN_REMOTE_PYTHON` / `_DIR` / `_MAX_PS` | Remote Python, work folder, time budget | `python3`, `~/langevin-jobs`, 100 ns |

## Project layout

```
backend/langevin/
  app.py         web server and API
  pipeline.py    the run: plan → check → approve → build → run → verify → report
  llm.py         Claude: planning and report writing
  plan.py        study plan schema and plan checks
  sim.py         OpenMM: preparation, system building, the simulation job
  interface.py   air-water slabs, surfactant monolayers, surface tension
  analysis.py    trajectory analysis
  gates.py       run checks and thresholds
  replicas.py    statistics across replica runs
  report.py      evidence-checked reports
  runner.py      local and remote (ssh) job execution
  store.py       SQLite database and audit log
frontend/index.html   the browser app
checks/               environment and calibration checks
docs/                 calibration notes
workspace/            runs and database (not in git)
```

## Results so far

| Check | Langevin | Reference |
|---|---|---|
| Water surface tension, TIP3P, 300 K | 53.7 ± 2.0 mN/m | 52.3 mN/m (Vega & de Miguel 2007) |
| SDS surface pressure–area curve, 45–87 Å² | Π rises from 5.9 to 23.4 mN/m on compression | 1 run per point; repeats pending |
| Protein check thresholds | 24 calibration runs, 5 proteins, 0 false failures | see `docs/calibration.md` |
| Single-run vs replica error bars | single-run RMSD error 9.8× too small | why replicas matter |

![SDS surface pressure against area per molecule: pressure rises from 5.9 mN/m at 87 Å² to 23.4 mN/m at 45 Å²; the 35 Å² point has negative surface tension and is excluded](docs/sds-isotherm.png)

At 35 Å² the film is squeezed past what it can hold flat: surface tension goes negative, and a check now fails such runs.

---

## Milestones

The goal is 10/10 on all three tracks. Ticked items are done.

### Track 1: Demo (now 8/10)

- [x] Plain English to verified report, end to end in the browser
- [x] Code checks graded by severity; failed checks withhold results
- [x] Every report number clickable to its source file
- [x] Proteins and surfactant monolayers
- [x] Replicas with between-run error bars
- [x] 3D trajectory viewer and live charts
- [ ] SDS surface pressure–area curve compared with published data *(curve done, 1 run per point; repeats and literature comparison pending)*
- [ ] Guided first-run tour and example gallery
- [ ] One-page shareable report (PDF or link)
- [ ] Polished frontend (components instead of one HTML file)

### Track 2: Research tool (now 4/10)

**Trust the numbers**
- [x] Protein thresholds calibrated on reference runs
- [x] Surface tension validated against literature for water
- [ ] Interface thresholds calibrated (currently estimates, marked "(E)")
- [ ] Planner benchmark: a fixed set of requests with expected plans, scored on every change
- [ ] Repeat SDS points to 3 replicas each

**Bigger and longer**
- [x] Remote runner over ssh (tested against a simulated server)
- [ ] First real job on a GPU machine
- [ ] Slurm/HPC job submission
- [ ] Nanosecond-scale runs and larger systems (100k+ atoms)

**Broader science**
- [ ] More surfactants and mixtures, at user-chosen concentrations
- [ ] Oil-water and solid-liquid interfaces
- [ ] Membranes and lipid bilayers
- [ ] Small molecules and ligands (OpenFF Sage)
- [ ] Coarse-grained models (Martini)
- [ ] Adsorption and porous materials
- [ ] Parameter sweeps planned and run as one study

**Knowledge and memory**
- [ ] Literature search with citations (RAG over papers), cited in plans and reports
- [ ] Memory across studies: reuse past runs, settings and lessons
- [ ] Export runs for publication (RO-Crate provenance package)

### Track 3: Production (now 2/10)

- [x] Version control (git)
- [x] Tamper-evident audit log
- [ ] Continuous integration: tests and environment check on every change
- [ ] Desktop app with a one-click installer
- [ ] AI-assistant access (MCP server) behind the same checks and approvals
- [ ] Multi-user: accounts, roles, shared projects
- [ ] Durable job worker that survives restarts
- [ ] Windows support
- [ ] Monitoring, error reporting and backups
- [ ] Security review (sandboxing, secrets, network exposure)
- [ ] User documentation and a versioned release

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) to get set up, and the [good first issues](../../issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) for places to start.

## License

[MIT](LICENSE)
