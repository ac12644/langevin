"""Verification gates computed from run artefacts. Rung 1 for plans lives in plan.py, rung 5 in report.py.

Thresholds marked (E) are uncalibrated first guesses. Thresholds marked (C) were checked against 24 valid protein
runs (1L2Y, 1VII, 1PGA, 1UBQ, 1LYZ; 300-400 K; checks/calibrate.py, docs/calibration.md) with no false failures.
"""
import numpy as np

from .plan import gate


def stat_ineff(x):
    """Statistical inefficiency g from the integrated autocorrelation (truncated at the first non-positive lag)."""
    x = np.asarray(x, float)
    n = len(x)
    x = x - x.mean()
    var = x.var()
    if n < 4 or var == 0:
        return 1.0
    g = 1.0
    for t in range(1, n // 2):
        c = np.dot(x[:-t], x[t:]) / ((n - t) * var)
        if c <= 0:
            break
        g += 2 * c * (1 - t / n)
    return max(1.0, g)


def equilibrated(x):
    """Discard the prefix that maximises the effective sample count. Returns (t0, g, n_eff)."""
    x = np.asarray(x, float)
    best = (0, stat_ineff(x), len(x) / stat_ineff(x))
    for frac in (0.1, 0.2, 0.3, 0.4, 0.5):
        t0 = int(len(x) * frac)
        g = stat_ineff(x[t0:])
        if (len(x) - t0) / g > best[2]:
            best = (t0, g, (len(x) - t0) / g)
    return best


def static_system(info, plan):
    q, edge = info["net_charge"], min(info["box_nm"])
    return [
        gate(1, "net charge", "pass" if abs(q) < 1e-3 else "fail", f"net charge {q:+.4f} e after neutralisation"),
        gate(1, "box vs cutoff", "pass" if edge > 2 * plan.cutoff_nm else "fail",
             f"shortest box edge {edge:.2f} nm, needs > {2 * plan.cutoff_nm:g} nm"),
    ]


def _tail(s):
    return s.iloc[len(s) // 2:]


def early_run(df, status, plan):
    m = status.get("minimize")
    ok = bool(m) and np.isfinite(m["after"]) and m["after"] < m["before"]
    nvt, npt = df[df.stage == "nvt"], df[df.stage == "npt"]
    tn = _tail(nvt.temperature_K).mean()
    d = abs(tn - plan.temperature_K)
    common = [
        gate(2, "minimisation", "pass" if ok else "fail",
             f"potential {m['before']:.0f} -> {m['after']:.0f} kJ/mol" if m else "no minimisation record"),
        gate(2, "NVT temperature", "pass" if d <= 5 else "warn" if d <= 10 else "fail",
             f"second-half mean {tn:.1f} K vs target {plan.temperature_K:g} K (pass <= 5 K) (C)"),
    ]
    if plan.kind == "interface":  # fixed box with vacuum: no NPT stage; slab density is checked after analysis
        eq = df[df.stage == "equil"]
        te = abs(_tail(eq.temperature_K).mean() - plan.temperature_K)
        return common + [gate(2, "equilibration temperature", "pass" if te <= 5 else "warn" if te <= 10 else "fail",
                              f"second-half mean of the NVT equilibration is {te:.1f} K from target (pass <= 5 K) (E)"),
                         config_matches(status.get("config"), plan)]
    rho = _tail(npt.density_gml).mean()
    # Solvated-protein density falls as water expands: ~1.02 g/mL at 300 K to ~0.91 at 400 K (TIP3P, 1 bar) (E)
    rho0 = 1.02 - 0.0011 * (plan.temperature_K - 300)
    lo, hi = rho0 - 0.03, rho0 + 0.03  # (C) valid runs: -0.008 to +0.003 from rho0
    return common + [
        gate(2, "NPT density", "pass" if lo <= rho <= hi else "fail",
             f"second-half mean {rho:.3f} g/mL (expected {lo:.3f}-{hi:.3f} at {plan.temperature_K:g} K) (C)"),
        gate(2, "barostat active", "pass" if npt.volume_nm3.std() > 0 else "fail",
             f"box volume std {npt.volume_nm3.std():.3f} nm^3 during NPT (zero means the box never changed)"),
        config_matches(status.get("config"), plan),
    ]


def config_matches(c, plan):
    """Compare the configuration read back from the running simulation with the approved plan."""
    if not c:
        return gate(2, "configuration matches plan", "fail", "the job did not record its configuration")
    close = lambda a, b: abs(a - b) <= 1e-6 * max(1.0, abs(b))
    iface = plan.kind == "interface"
    want = [("time step (fs)", c["timestep_fs"], plan.timestep_fs), ("thermostat (K)", c["thermostat_K"], plan.temperature_K),
            ("cutoff (nm)", c["cutoff_nm"], plan.cutoff_nm), ("seed", c["seed"], plan.seed)]
    if not iface:
        want += [("barostat temperature (K)", c["barostat_K"], plan.temperature_K),
                 ("barostat pressure (bar)", c["barostat_bar"], plan.pressure_bar)]
    else:  # CHARMM36 is parameterised with LJ switched off between cutoff-0.2 nm and the cutoff
        want += [("LJ switch start (nm)", c.get("switch_nm") or 0.0, plan.cutoff_nm - 0.2)]
    bad = [f"{n}: ran {got:g}, plan {exp:g}" for n, got, exp in want if not close(got, exp)]
    if c["nonbonded_method"] != "PME":
        bad.append(f"electrostatics: ran {c['nonbonded_method']}, plan PME")
    if iface and c["barostat_frequency"]:
        bad.append("a barostat ran on a slab with vacuum (the box must stay fixed)")
    if not iface and c["barostat_frequency"] <= 0:
        bad.append("barostat frequency is 0 (pressure never controlled)")
    if plan.constraints == "HBonds" and c["constraints_without_hydrogen"]:
        bad.append(f"{c['constraints_without_hydrogen']} constraints between heavy atoms, plan HBonds")
    return gate(2, "configuration matches plan", "fail" if bad else "pass",
                "; ".join(bad) or f"time step, thermostat, {'fixed box, LJ switch' if iface else 'barostat'}, cutoff, "
                                  f"PME, constraints ({c['constraints']}) and seed read back from the running "
                                  "simulation match the plan")


def physical(df, status, plan):
    prod = df[df.stage == "production"]
    t, pe, time_ps = prod.temperature_K.to_numpy(), prod.potential_kJmol.to_numpy(), prod.time_ps.to_numpy()
    expected = np.sqrt(2 / status["dof"])
    ratio = (t.std(ddof=1) / t.mean()) / expected
    dt_mean = abs(t.mean() - plan.temperature_K)
    slope, icept = np.polyfit(time_ps, pe, 1)
    resid = pe - (slope * time_ps + icept)  # spread around the trend, so the trend cannot hide in its own yardstick
    z = abs(slope * (time_ps[-1] - time_ps[0])) / resid.std(ddof=2)
    return [
        gate(3, "kinetic energy distribution", "pass" if 0.7 <= ratio <= 1.3 else "warn" if 0.5 <= ratio <= 2 else "fail",
             f"temperature fluctuation is {ratio:.2f}x the canonical expectation sqrt(2/dof) (pass 0.7-1.3) (C)"),
        gate(3, "production temperature", "pass" if dt_mean <= 3 else "warn" if dt_mean <= 6 else "fail",
             f"mean {t.mean():.2f} K vs target {plan.temperature_K:g} K (pass <= 3 K) (C)"),
        gate(3, "potential energy drift", "pass" if z < 2 else "warn" if z < 4 else "fail",
             f"linear trend across production = {z:.1f} standard deviations (pass < 2; about 1 valid run in 24 warns) (C)"),
    ]


def statistics(metrics, n_replicas=1):
    out = []
    for key, m in metrics.items():
        if m.get("n_eff") is None:
            continue
        ne = m["n_eff"]
        out.append(gate(4, f"samples: {m['label']}", "pass" if ne >= 20 else "warn" if ne >= 5 else "fail",
                        f"{ne:.1f} effective samples after discarding {m['discarded']} frames (pass >= 20)"))
    out.append(gate(4, "replicas", "pass" if n_replicas >= 3 else "warn",
                    f"{n_replicas} independent replica(s) with this plan"
                    + (": uncertainties between runs are reported in the Replicas section" if n_replicas >= 2 else
                       ": uncertainties are within-run only") + " (want >= 3)"))
    return out
