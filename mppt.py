"""
MPPT extension: maximum power point tracking under partial shading.

Phenomenological multi-peak P-V model: array power is a sum of skewed
bumps, one per bypass-diode substring, so partial shading creates
several local peaks with the global peak at high or low voltage
depending on the shading pattern. This is NOT a single-diode physics
model; it reproduces the multi-peak structure MPPT algorithms must
handle, not cell-level behaviour. No temperature, ageing, converter
dynamics or irradiance transients within a run; measurement noise is
Gaussian on measured power only.

Controllers: Perturb & Observe, Incremental Conductance, particle
swarm global search (then P&O refine), and hybrid coarse scan + P&O
refine. Scenarios: uniform irradiance, partial shading (global peak
at high voltage), severe shading (global peak at low voltage), plus
100 Monte Carlo random shading patterns.

Coupling: mean Monte Carlo MPPT efficiencies for P&O vs the hybrid
are applied as solar scaling factors in the dispatch layer
(microgrid.py MPC, 100 days), quantifying what tracker quality does
to operating cost and unmet load.

Run: python3 mppt.py
Outputs: results_mppt.csv, results_mppt.txt, mppt_curves.png/.svg,
         mppt_efficiency.png/.svg
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import microgrid as mg

OUT = os.path.dirname(os.path.abspath(__file__))
STEPS = 250                 # control steps per run (e.g. 25 s at 10 Hz)
V_MIN, V_MAX, V_START = 20.0, 390.0, 350.0
NOISE_KW = 0.02             # measurement noise sigma, kW
SHAPE_K = 18.0  # narrow enough for distinct local peaks/valleys


def pv_power(v, peaks):
    """Array power (kW) at voltage v. peaks = [(V_peak, P_peak_kW), ...]."""
    v = np.asarray(v, dtype=float)
    p = np.zeros_like(v)
    for vp, pp in peaks:
        x = np.clip(v / vp, 1e-9, None)
        p = p + pp * x ** SHAPE_K * np.exp(SHAPE_K * (1.0 - x))
    return p


def global_peak(peaks):
    vs = np.linspace(V_MIN, V_MAX, 4001)
    ps = pv_power(vs, peaks)
    i = int(np.argmax(ps))
    return float(vs[i]), float(ps[i])


SCENARIOS = {
    "uniform": [(300.0, 12.0)],
    "partial_shading_highV_global": [(100.0, 4.5), (200.0, 6.5), (330.0, 8.5)],
    "severe_shading_lowV_global": [(100.0, 8.5), (210.0, 6.0), (330.0, 4.0)],
}


def run_po(peaks, noise, v_start=V_START, step_v=4.0, steps=STEPS, trace=None):
    v, direction, prev_meas = v_start, -1.0, None
    for t in range(steps):
        p = float(pv_power(v, peaks))
        trace.append((v, p))
        meas = p + noise[len(trace) - 1]
        if prev_meas is not None and meas < prev_meas:
            direction = -direction
        prev_meas = meas
        v = float(np.clip(v + direction * step_v, V_MIN, V_MAX))
    return trace


def run_inccond(peaks, noise, steps=STEPS):
    trace = []
    v = V_START
    prev_v = prev_i = None
    for t in range(steps):
        p = float(pv_power(v, peaks))
        trace.append((v, p))
        meas = max(p + noise[t], 0.0)
        i = meas / v
        if prev_v is None or abs(v - prev_v) < 1e-9:
            dv_step = -4.0
        else:
            di_dv = (i - prev_i) / (v - prev_v)
            dp_dv = v * (di_dv + i / v)          # = dP/dV estimate, kW/V
            step_v = float(np.clip(abs(dp_dv) * 80.0, 0.5, 6.0))
            dv_step = step_v if dp_dv > 0 else -step_v
        prev_v, prev_i = v, i
        v = float(np.clip(v + dv_step, V_MIN, V_MAX))
    return trace


def run_pso(peaks, noise, rng, particles=8, iterations=10):
    trace = []
    # Stratified initialisation so particles cover the voltage range
    # (standard practice; purely random starts can miss narrow peaks).
    pos = np.linspace(50.0, 370.0, particles) + rng.normal(0, 10.0, particles)
    vel = rng.uniform(-30.0, 30.0, particles)
    pbest_pos = pos.copy()
    pbest_val = np.full(particles, -np.inf)
    gbest_pos, gbest_val = float(pos[0]), -np.inf
    for _ in range(iterations):
        for j in range(particles):
            p = float(pv_power(pos[j], peaks))
            trace.append((float(pos[j]), p))
            meas = p + noise[len(trace) - 1]
            if meas > pbest_val[j]:
                pbest_val[j], pbest_pos[j] = meas, pos[j]
            if meas > gbest_val:
                gbest_val, gbest_pos = meas, float(pos[j])
        r1, r2 = rng.random(particles), rng.random(particles)
        vel = 0.7 * vel + 1.5 * r1 * (pbest_pos - pos) + 1.5 * r2 * (gbest_pos - pos)
        vel = np.clip(vel, -60.0, 60.0)
        pos = np.clip(pos + vel, V_MIN, V_MAX)
    return run_po(peaks, noise, v_start=gbest_pos, step_v=3.0,
                  steps=STEPS - len(trace), trace=trace)


def run_hybrid(peaks, noise):
    trace = []
    scan_vs = np.arange(40.0, 381.0, 20.0)
    best_v, best_meas = float(scan_vs[0]), -np.inf
    for v in scan_vs:
        p = float(pv_power(v, peaks))
        trace.append((float(v), p))
        meas = p + noise[len(trace) - 1]
        if meas > best_meas:
            best_meas, best_v = meas, float(v)
    return run_po(peaks, noise, v_start=best_v, step_v=3.0,
                  steps=STEPS - len(trace), trace=trace)


CONTROLLERS = ["Perturb & Observe", "Incremental Conductance", "PSO + refine",
               "Hybrid scan + P&O"]


def run_controller(name, peaks, noise, seed):
    rng = np.random.default_rng(seed)
    if name == "Perturb & Observe":
        return run_po(peaks, noise, trace=[])
    if name == "Incremental Conductance":
        return run_inccond(peaks, noise)
    if name == "PSO + refine":
        return run_pso(peaks, noise, rng)
    if name == "Hybrid scan + P&O":
        return run_hybrid(peaks, noise)
    raise ValueError(name)


def metrics(trace, p_global):
    powers = np.array([p for _, p in trace])
    eff = float(powers.sum() / (p_global * len(powers)))
    final = float(powers[-25:].mean() / p_global)
    settling = None
    ok = powers >= 0.97 * p_global
    for t in range(len(powers)):
        if ok[t:].all():
            settling = t
            break
    return {"efficiency": eff, "final_vs_global": final,
            "settling_step": settling, "trapped": bool(final < 0.95)}


def evaluate(peaks, seed):
    _, p_global = global_peak(peaks)
    noise = np.random.default_rng(seed).normal(0, NOISE_KW, STEPS)
    out = {}
    for name in CONTROLLERS:
        trace = run_controller(name, peaks, noise, seed + 7)
        out[name] = (metrics(trace, p_global), trace)
    return p_global, out


def coupling(eff_poor, eff_good, n_days=100):
    """MPC dispatch cost/unmet with solar scaled by MPPT efficiency."""
    rows = {}
    for label, eff in [("P&O efficiency", eff_poor), ("Hybrid efficiency", eff_good)]:
        ms = []
        for d in range(n_days):
            rng = np.random.default_rng(10_000 + d)
            solar, load, df, ls = mg.make_day(rng)
            solar_f, load_f = mg.make_forecast(
                np.random.default_rng(50_000 + d), df, ls, "gaussian")
            m, _ = mg.run_day("mpc", solar * eff, load, solar_f * eff, load_f)
            ms.append(m)
        rows[label] = {
            "efficiency": eff,
            "cost_per_day": float(np.mean(
                [m["cost"] - (m["end_soc"] - mg.SOC0) * mg.BATT_KWH * 0.70
                 for m in ms])),
            "unmet_kwh": float(np.mean([m["unmet"] for m in ms])),
            "backup_kwh": float(np.mean([m["backup"] for m in ms])),
        }
    return rows


def main(n_mc=100):
    rows = []
    traces = {}
    for si, (scenario, peaks) in enumerate(SCENARIOS.items()):
        v_g, p_g = global_peak(peaks)
        _, out = evaluate(peaks, seed=100 + si)
        traces[scenario] = out
        for name in CONTROLLERS:
            m, _ = out[name]
            rows.append({"section": "scenario", "scenario": scenario,
                         "controller": name, "global_peak_kw": round(p_g, 3),
                         "global_peak_v": round(v_g, 1), **{
                             k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in m.items()}})
            print(f"{scenario:32s} {name:26s} eff {m['efficiency']:.3f} "
                  f"final {m['final_vs_global']:.3f} settle {m['settling_step']} "
                  f"trapped {m['trapped']}")

    # Monte Carlo random shading
    mc = {name: [] for name in CONTROLLERS}
    for d in range(n_mc):
        rng = np.random.default_rng(20_000 + d)
        peaks = [(float(v + rng.normal(0, 10)), float(rng.uniform(3.0, 10.0)))
                 for v in (100.0, 210.0, 330.0)]
        _, out = evaluate(peaks, seed=30_000 + d)
        for name in CONTROLLERS:
            mc[name].append(out[name][0])
    mc_summary = {}
    for name in CONTROLLERS:
        ms = mc[name]
        settled = [m["settling_step"] for m in ms if m["settling_step"] is not None]
        mc_summary[name] = {
            "efficiency": float(np.mean([m["efficiency"] for m in ms])),
            "final_vs_global": float(np.mean([m["final_vs_global"] for m in ms])),
            "trapping_rate": float(np.mean([m["trapped"] for m in ms])),
            "settling_step_median": float(np.median(settled)) if settled else None,
            "settled_share": len(settled) / len(ms),
        }
        rows.append({"section": "monte_carlo", "scenario": f"{n_mc} random shading",
                     "controller": name, "global_peak_kw": "",
                     "global_peak_v": "",
                     "efficiency": round(mc_summary[name]["efficiency"], 4),
                     "final_vs_global": round(mc_summary[name]["final_vs_global"], 4),
                     "settling_step": mc_summary[name]["settling_step_median"],
                     "trapped": round(mc_summary[name]["trapping_rate"], 4)})
        s = mc_summary[name]
        print(f"Monte Carlo ({n_mc})          {name:26s} eff {s['efficiency']:.3f} "
              f"final {s['final_vs_global']:.3f} trap {s['trapping_rate']:.2f} "
              f"settle_med {s['settling_step_median']}")

    coup = coupling(mc_summary["Perturb & Observe"]["efficiency"],
                    mc_summary["Hybrid scan + P&O"]["efficiency"])
    for label, r in coup.items():
        print(f"Coupling {label:20s} eff {r['efficiency']:.3f} "
              f"MPC cost ${r['cost_per_day']:.2f}/day unmet {r['unmet_kwh']:.3f} "
              f"backup {r['backup_kwh']:.1f} kWh")

    with open(os.path.join(OUT, "results_mppt.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [
        "MPPT under partial shading (phenomenological multi-peak P-V model)",
        f"{STEPS} control steps per run, start {V_START:.0f} V, "
        f"measurement noise sigma {NOISE_KW} kW.",
        "Efficiency = harvested energy / energy at the global peak.",
        "Trapped = final power below 95% of the global peak.", ""]
    for scenario, peaks in SCENARIOS.items():
        v_g, p_g = global_peak(peaks)
        lines.append(f"{scenario}: global peak {p_g:.2f} kW at {v_g:.0f} V")
        for r in rows:
            if r["section"] == "scenario" and r["scenario"] == scenario:
                lines.append(
                    f"  {r['controller']:26s} efficiency {r['efficiency']:.3f}  "
                    f"final {r['final_vs_global']:.3f} of global  "
                    f"settling step {r['settling_step']}  trapped {r['trapped']}")
        lines.append("")
    lines.append(f"Monte Carlo: {n_mc} random 3-peak shading patterns")
    for name in CONTROLLERS:
        s = mc_summary[name]
        lines.append(
            f"  {name:26s} mean efficiency {s['efficiency']:.3f}  "
            f"final {s['final_vs_global']:.3f}  trapping rate "
            f"{s['trapping_rate']:.2f}  median settling step "
            f"{s['settling_step_median']}")
    lines += ["", "Coupling to dispatch layer (microgrid.py MPC, 100 days,",
              "solar scaled by mean Monte Carlo MPPT efficiency):"]
    for label, r in coup.items():
        lines.append(
            f"  {label:20s} efficiency {r['efficiency']:.3f}  "
            f"MPC cost ${r['cost_per_day']:.2f}/day  "
            f"unmet {r['unmet_kwh']:.3f} kWh/day  "
            f"backup {r['backup_kwh']:.1f} kWh/day")
    lines += ["",
              "Limitations: phenomenological P-V bumps, not a single-diode",
              "model; no temperature, converter dynamics or moving shade",
              "within a run; coupling uses a scalar mean efficiency, not",
              "time-varying tracker behaviour inside each dispatch day."]
    with open(os.path.join(OUT, "results_mppt.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- Plots ----
    vs = np.linspace(V_MIN, V_MAX, 800)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for scenario, peaks in SCENARIOS.items():
        axes[0].plot(vs, pv_power(vs, peaks), lw=2, label=scenario)
        v_g, p_g = global_peak(peaks)
        axes[0].plot([v_g], [p_g], "o", ms=6)
    axes[0].set_xlabel("Array voltage (V)")
    axes[0].set_ylabel("Power (kW)")
    axes[0].set_title("P-V curves (dots = global peaks)")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(alpha=0.3)
    severe = traces["severe_shading_lowV_global"]
    for name in CONTROLLERS:
        powers = [p for _, p in severe[name][1]]
        axes[1].plot(powers, lw=1.6, label=name)
    _, p_g = global_peak(SCENARIOS["severe_shading_lowV_global"])
    axes[1].axhline(p_g, color="grey", ls="--", label="Global peak")
    axes[1].set_xlabel("Control step")
    axes[1].set_ylabel("Power (kW)")
    axes[1].set_title("Severe shading: power trajectory")
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"mppt_curves.{ext}"), dpi=200)
    plt.close(fig)

    labels = ["Uniform", "Partial\n(high-V global)", "Severe\n(low-V global)",
              "Monte Carlo\nmean"]
    keys = list(SCENARIOS.keys())
    x = np.arange(len(labels))
    width = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, name in enumerate(CONTROLLERS):
        effs = [next(r["efficiency"] for r in rows
                     if r["section"] == "scenario" and r["scenario"] == k
                     and r["controller"] == name) for k in keys]
        effs.append(mc_summary[name]["efficiency"])
        axes[0].bar(x + (i - 1.5) * width, effs, width, label=name)
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].set_ylabel("Tracking efficiency")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Efficiency by scenario")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(axis="y", alpha=0.3)
    traps = [mc_summary[name]["trapping_rate"] for name in CONTROLLERS]
    axes[1].bar(CONTROLLERS, traps, color="#d55e00")
    axes[1].set_ylabel("Trapping rate")
    axes[1].set_title(f"Local-peak trapping, {n_mc} random patterns")
    axes[1].tick_params(axis="x", rotation=20, labelsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"mppt_efficiency.{ext}"), dpi=200)
    plt.close(fig)
    print("Wrote results_mppt.csv/.txt and plots to", OUT)


if __name__ == "__main__":
    main()
