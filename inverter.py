"""
Grid-forming inverter frequency control for a low-inertia islanded microgrid.

Extension of microgrid.py: the dispatch layer decides battery energy over
hours; this layer decides battery power over seconds when frequency moves.

Model (single-bus equivalent, 50 Hz nominal):
  Swing equation  M df/dt = P_gov + P_batt - P_disturbance - D (f - f0)
  with M = 2 H S_base / f0, H = 2.5 s (inverter-dominated, low inertia).
  A diesel genset governor (droop gain, 1 s lag, limited headroom) is the
  slow primary response. The battery inverter (+/-6 kW, same rating as
  the dispatch layer) provides fast support under four controllers:

  1. No frequency support   battery idle, genset governor only
  2. Droop                  P = -Kp (f - f0)
  3. Droop + virtual inertia (VSG)   adds P = -Mv df/dt (filtered)
  4. Adaptive VSG + secondary       gains scale with |RoCoF| and SOC
     headroom; an integral term restores frequency to 50 Hz

Disturbances: +3 kW load step, -4 kW solar drop (0.5 s cloud ramp), and
200 Monte Carlo events (random size 1.5-4 kW, type, timing, ramp).
SOC coupling: support at SOC 0.55 (dispatch start point, full 6 kW) is
compared with SOC 0.30 (the dispatch reserve floor, discharge derated
to 2 kW to protect the reserve).

Limitations: no voltage or reactive-power dynamics, no inverter
switching or current-limit detail, single-bus equivalent (no network,
no phase angles), genset governor is a first-order approximation, and
secondary restoration by battery alone is a seconds-to-minutes bridge:
sustained restoration must be handed back to the dispatch layer
(genset redispatch), which the energy numbers below make concrete.

Run: python3 inverter.py
Outputs: results_inverter.csv, results_inverter.txt,
         inverter_frequency.png/.svg, inverter_metrics.png/.svg
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
F0 = 50.0
S_BASE = 20.0          # kVA system base
H_INERTIA = 2.5        # s, low-inertia islanded system
M_SWING = 2 * H_INERTIA * S_BASE / F0   # kW s / Hz  (= 2.0)
D_LOAD = 0.25          # kW/Hz load frequency relief
KG_GOV, TAU_GOV, GOV_HEADROOM = 2.5, 1.0, 4.0   # genset governor
P_BATT_MAX = 6.0       # kW, same inverter as dispatch layer
TAU_INV = 0.08         # s inverter power-response lag
KP_DROOP = 4.0         # kW/Hz
MV_VSG = 1.2           # kW s / Hz virtual inertia (adds 60% to M_SWING)
TAU_DERIV = 0.06       # s RoCoF estimation filter
KI_SEC = 1.2           # kW/(Hz s) secondary integral gain
BATT_KWH = 24.0
SOC_RESERVE = 0.30
DT = 0.002
T_END = 20.0
CONTROLLERS = ["none", "droop", "vsg", "adaptive"]
LABELS = {"none": "No support", "droop": "Droop",
          "vsg": "Droop + virtual inertia",
          "adaptive": "Adaptive VSG + secondary"}


def headroom(soc):
    """Discharge cap and gain factor from dispatch-layer SOC.

    At/above SOC 0.55 the inverter has full 6 kW. At the 0.30 reserve
    floor the dispatch shield derates discharge to 2 kW so frequency
    support cannot silently spend the reserve.
    """
    frac = np.clip((soc - SOC_RESERVE) / (0.55 - SOC_RESERVE), 0.0, 1.0)
    p_cap = 2.0 + (P_BATT_MAX - 2.0) * frac
    gain_factor = 0.35 + 0.65 * frac
    return p_cap, gain_factor


def simulate(controller, disturbance, t_event=2.0, ramp=0.0, soc=0.55):
    """One event. disturbance > 0 is a power deficit (load up / solar down)."""
    n = int(T_END / DT) + 1
    t = np.linspace(0, T_END, n)
    f = np.full(n, F0)
    p_batt = np.zeros(n)
    p_gov = 0.0
    p_inv = 0.0          # inverter output after lag
    f_filt = F0
    integral = 0.0
    p_cap, gain_factor = headroom(soc)
    for i in range(n - 1):
        df = f[i] - F0
        rocof_est = (f[i] - f_filt) / TAU_DERIV
        # --- controller command ---
        if controller == "none":
            p_cmd = 0.0
        elif controller == "droop":
            p_cmd = -KP_DROOP * df
        elif controller == "vsg":
            p_cmd = -KP_DROOP * df - MV_VSG * rocof_est
        elif controller == "adaptive":
            urgency = min(abs(rocof_est) / 1.0, 1.0)
            kp = KP_DROOP * (1 + 0.8 * urgency) * gain_factor
            mv = MV_VSG * (1 + 0.8 * urgency) * gain_factor
            integral += -df * DT
            p_sec = np.clip(KI_SEC * integral, -4.5, 4.5)
            if abs(p_sec) >= 4.5 and np.sign(-df) == np.sign(p_sec):
                integral -= -df * DT   # anti-windup
            p_cmd = -kp * df - mv * rocof_est + p_sec
        else:
            raise ValueError(controller)
        p_cmd = np.clip(p_cmd, -P_BATT_MAX, p_cap)
        # --- plant ---
        if ramp > 0:
            dist = disturbance * np.clip((t[i] - t_event) / ramp, 0, 1)
        else:
            dist = disturbance if t[i] >= t_event else 0.0
        gov_target = np.clip(-KG_GOV * df, -GOV_HEADROOM, GOV_HEADROOM)
        p_gov += DT / TAU_GOV * (gov_target - p_gov)
        p_inv += DT / TAU_INV * (p_cmd - p_inv)
        dfdt = (p_gov + p_inv - dist - D_LOAD * df) / M_SWING
        f[i + 1] = f[i] + DT * dfdt
        f_filt += DT / TAU_DERIV * (f[i] - f_filt)
        p_batt[i + 1] = p_inv
    return t, f, p_batt


def metrics(t, f, p_batt, t_event=2.0):
    post = t >= t_event
    nadir = f[post].min()
    # 100 ms windowed RoCoF, as protection relays measure it
    w = int(0.1 / DT)
    rocof = np.abs(f[w:] - f[:-w]) / 0.1
    max_rocof = rocof[t[w:] >= t_event].max()
    f_final = f[t >= T_END - 2].mean()
    outside = np.where(post & (np.abs(f - f_final) > 0.05))[0]
    settling = (t[outside[-1]] - t_event) if len(outside) else 0.0
    energy_wh = np.clip(p_batt, 0, None).sum() * DT / 3.6  # kW s -> Wh
    return dict(nadir=nadir, max_rocof=max_rocof, settling=settling,
                ss_error=f_final - F0, peak_batt=np.abs(p_batt).max(),
                energy_wh=energy_wh)


def monte_carlo(controller, soc=0.55, n=200, seed=7):
    """Vectorised across scenarios: same plant/controller as simulate()."""
    rng = np.random.default_rng(seed)
    size = rng.uniform(1.5, 4.0, n)
    t_event = rng.uniform(1.0, 3.0, n)
    ramp = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(0.2, 1.0, n))
    steps = int(T_END / DT) + 1
    f = np.full(n, F0); f_filt = np.full(n, F0)
    p_gov = np.zeros(n); p_inv = np.zeros(n); integral = np.zeros(n)
    p_cap, gain_factor = headroom(soc)
    nadir = np.full(n, F0); peak = np.zeros(n); energy = np.zeros(n)
    f_hist = np.empty((n, steps)); f_hist[:, 0] = f
    for i in range(steps - 1):
        ti = i * DT
        df = f - F0
        rocof_est = (f - f_filt) / TAU_DERIV
        if controller == "none":
            p_cmd = np.zeros(n)
        elif controller == "droop":
            p_cmd = -KP_DROOP * df
        elif controller == "vsg":
            p_cmd = -KP_DROOP * df - MV_VSG * rocof_est
        elif controller == "adaptive":
            urgency = np.minimum(np.abs(rocof_est), 1.0)
            kp = KP_DROOP * (1 + 0.8 * urgency) * gain_factor
            mv = MV_VSG * (1 + 0.8 * urgency) * gain_factor
            integral = integral - df * DT
            p_sec = np.clip(KI_SEC * integral, -4.5, 4.5)
            p_cmd = -kp * df - mv * rocof_est + p_sec
        else:
            raise ValueError(controller)
        p_cmd = np.clip(p_cmd, -P_BATT_MAX, p_cap)
        dist = np.where(ramp > 0,
                        size * np.clip((ti - t_event) / np.maximum(ramp, 1e-9), 0, 1),
                        np.where(ti >= t_event, size, 0.0))
        gov_target = np.clip(-KG_GOV * df, -GOV_HEADROOM, GOV_HEADROOM)
        p_gov = p_gov + DT / TAU_GOV * (gov_target - p_gov)
        p_inv = p_inv + DT / TAU_INV * (p_cmd - p_inv)
        f = f + DT * (p_gov + p_inv - dist - D_LOAD * df) / M_SWING
        f_filt = f_filt + DT / TAU_DERIV * (f - f_filt)
        f_hist[:, i + 1] = f
        peak = np.maximum(peak, np.abs(p_inv))
        energy += np.clip(p_inv, 0, None) * DT / 3.6
    t = np.linspace(0, T_END, steps)
    rows = []
    w = int(0.1 / DT)
    for j in range(n):
        post = t >= t_event[j]
        rocof = np.abs(f_hist[j, w:] - f_hist[j, :-w]) / 0.1
        f_final = f_hist[j, t >= T_END - 2].mean()
        outside = np.where(post & (np.abs(f_hist[j] - f_final) > 0.05))[0]
        rows.append(dict(
            nadir=f_hist[j, post].min(),
            max_rocof=rocof[t[w:] >= t_event[j]].max(),
            settling=(t[outside[-1]] - t_event[j]) if len(outside) else 0.0,
            ss_error=f_final - F0, peak_batt=peak[j], energy_wh=energy[j]))
    return rows


def agg(rows, key, q=None):
    vals = np.array([r[key] for r in rows])
    return np.percentile(vals, q) if q else vals.mean()


def main():
    scenarios = [("load_step_3kw", 3.0, 0.0), ("solar_drop_4kw", 4.0, 0.5)]
    rows = []
    traces = {}
    for name, size, ramp in scenarios:
        for c in CONTROLLERS:
            t, f, p = simulate(c, size, 2.0, ramp, soc=0.55)
            traces[(name, c)] = (t, f, p)
            m = metrics(t, f, p)
            rows.append(dict(scenario=name, controller=LABELS[c], soc=0.55, **m))
            print(f"{name:16s} {LABELS[c]:26s} nadir {m['nadir']:.2f} Hz  "
                  f"RoCoF {m['max_rocof']:.2f} Hz/s  settle {m['settling']:.1f} s  "
                  f"ss err {m['ss_error']:+.2f} Hz  peak batt {m['peak_batt']:.1f} kW  "
                  f"energy {m['energy_wh']:.0f} Wh")

    # SOC coupling: adaptive controller at dispatch start vs reserve floor
    soc_rows = {}
    for soc in (0.55, 0.30):
        t, f, p = simulate("adaptive", 4.0, 2.0, 0.5, soc=soc)
        m = metrics(t, f, p)
        soc_rows[soc] = m
        rows.append(dict(scenario="solar_drop_4kw_soc", controller=LABELS["adaptive"],
                         soc=soc, **m))
        print(f"SOC {soc:.2f} adaptive solar drop: nadir {m['nadir']:.2f} Hz  "
              f"peak batt {m['peak_batt']:.1f} kW  energy {m['energy_wh']:.0f} Wh")

    mc = {}
    for c in CONTROLLERS:
        mc[c] = monte_carlo(c, soc=0.55)
        rows.append(dict(scenario="monte_carlo_mean", controller=LABELS[c], soc=0.55,
                         nadir=agg(mc[c], "nadir"), max_rocof=agg(mc[c], "max_rocof"),
                         settling=agg(mc[c], "settling"), ss_error=agg(mc[c], "ss_error"),
                         peak_batt=agg(mc[c], "peak_batt"),
                         energy_wh=agg(mc[c], "energy_wh")))
        below = np.mean([r["nadir"] < 49.5 for r in mc[c]]) * 100
        print(f"MC200 {LABELS[c]:26s} mean nadir {agg(mc[c],'nadir'):.2f} Hz  "
              f"p5 nadir {agg(mc[c],'nadir',5):.2f}  mean RoCoF {agg(mc[c],'max_rocof'):.2f}  "
              f"below 49.5 Hz {below:.0f}%  ss err {agg(mc[c],'ss_error'):+.2f}")
    mc_low = monte_carlo("adaptive", soc=0.30)
    rows.append(dict(scenario="monte_carlo_mean", controller=LABELS["adaptive"],
                     soc=0.30, nadir=agg(mc_low, "nadir"),
                     max_rocof=agg(mc_low, "max_rocof"),
                     settling=agg(mc_low, "settling"),
                     ss_error=agg(mc_low, "ss_error"),
                     peak_batt=agg(mc_low, "peak_batt"),
                     energy_wh=agg(mc_low, "energy_wh")))
    print(f"MC200 adaptive at SOC 0.30: mean nadir {agg(mc_low,'nadir'):.2f} Hz  "
          f"below 49.5 Hz {np.mean([r['nadir'] < 49.5 for r in mc_low])*100:.0f}%")

    with open(os.path.join(OUT, "results_inverter.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items()})

    def get(scenario, controller):
        return next(r for r in rows if r["scenario"] == scenario
                    and r["controller"] == LABELS[controller] and r["soc"] == 0.55)
    ls = {c: get("load_step_3kw", c) for c in CONTROLLERS}
    sd = {c: get("solar_drop_4kw", c) for c in CONTROLLERS}
    energy_above_reserve = (0.55 - SOC_RESERVE) * BATT_KWH
    lines = [
        "Inverter frequency control, low-inertia islanded microgrid (50 Hz)",
        f"Swing model: H = {H_INERTIA} s on {S_BASE:.0f} kVA base, genset governor "
        f"primary response, battery inverter +/-{P_BATT_MAX:.0f} kW.",
        "",
        "Load step +3 kW (SOC 0.55):",
    ]
    for c in CONTROLLERS:
        m = ls[c]
        lines.append(f"  {LABELS[c]:26s} nadir {m['nadir']:.2f} Hz  RoCoF "
                     f"{m['max_rocof']:.2f} Hz/s  settling {m['settling']:.1f} s  "
                     f"steady-state error {m['ss_error']:+.2f} Hz  peak battery "
                     f"{m['peak_batt']:.1f} kW  energy {m['energy_wh']:.0f} Wh")
    lines += ["", "Solar drop -4 kW over 0.5 s (SOC 0.55):"]
    for c in CONTROLLERS:
        m = sd[c]
        lines.append(f"  {LABELS[c]:26s} nadir {m['nadir']:.2f} Hz  RoCoF "
                     f"{m['max_rocof']:.2f} Hz/s  settling {m['settling']:.1f} s  "
                     f"steady-state error {m['ss_error']:+.2f} Hz  peak battery "
                     f"{m['peak_batt']:.1f} kW  energy {m['energy_wh']:.0f} Wh")
    lines += ["", "Monte Carlo, 200 random disturbances 1.5-4 kW (SOC 0.55):"]
    for c in CONTROLLERS:
        below = np.mean([r["nadir"] < 49.5 for r in mc[c]]) * 100
        lines.append(f"  {LABELS[c]:26s} mean nadir {agg(mc[c],'nadir'):.2f} Hz  "
                     f"5th-percentile nadir {agg(mc[c],'nadir',5):.2f} Hz  mean RoCoF "
                     f"{agg(mc[c],'max_rocof'):.2f} Hz/s  below 49.5 Hz in "
                     f"{below:.0f}% of events  steady-state error "
                     f"{agg(mc[c],'ss_error'):+.2f} Hz")
    lines += [
        "",
        "Coupling to the dispatch layer (SOC):",
        f"  At SOC 0.55 the battery holds {energy_above_reserve:.1f} kWh above the "
        f"0.30 reserve floor and the full {P_BATT_MAX:.0f} kW discharge is available: "
        f"adaptive nadir on the solar drop is {soc_rows[0.55]['nadir']:.2f} Hz.",
        f"  At the SOC 0.30 reserve floor, discharge is derated to 2 kW to protect "
        f"the reserve: adaptive nadir degrades to {soc_rows[0.30]['nadir']:.2f} Hz and "
        f"Monte Carlo mean nadir from {agg(mc['adaptive'],'nadir'):.2f} to "
        f"{agg(mc_low,'nadir'):.2f} Hz. A dispatch policy that parks the battery at "
        f"its reserve floor therefore spends frequency security; the reserve is "
        f"doing two jobs and should be sized for both.",
        f"  One event uses only tens of Wh, so power headroom binds first; but "
        f"secondary restoration held by battery alone at 3 kW would spend the "
        f"{energy_above_reserve:.1f} kWh above reserve in about "
        f"{energy_above_reserve/3:.1f} hours, so sustained restoration must be "
        f"handed back to dispatch (genset redispatch).",
        "",
        "Limitations: single-bus equivalent, no voltage/reactive-power or "
        "switching dynamics, first-order genset governor, illustrative gains. "
        "Synthetic disturbances, no field data.",
    ]
    with open(os.path.join(OUT, "results_inverter.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # ---- Frequency traces ----
    colors = {"none": "#7f7f7f", "droop": "#009e73", "vsg": "#cc79a7",
              "adaptive": "#0072b2"}
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, (name, title) in zip(axes, [("load_step_3kw", "Load step +3 kW"),
                                        ("solar_drop_4kw", "Solar drop -4 kW (0.5 s ramp)")]):
        for c in CONTROLLERS:
            t, f, _ = traces[(name, c)]
            ax.plot(t, f, label=LABELS[c], color=colors[c], lw=2)
        ax.axhline(50, color="grey", ls=":", lw=1)
        ax.axhline(49.5, color="#d55e00", ls="--", lw=1, label="49.5 Hz")
        ax.set_xlim(0, 12)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(ncol=3, fontsize=8, frameon=False)
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"inverter_frequency.{ext}"), dpi=200)
    plt.close(fig)

    # ---- Metrics ----
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    names = [LABELS[c] for c in CONTROLLERS]
    cols = [colors[c] for c in CONTROLLERS]
    panels = [
        (axes[0, 0], [agg(mc[c], "nadir") for c in CONTROLLERS],
         "Monte Carlo mean frequency nadir", "Hz"),
        (axes[0, 1], [agg(mc[c], "max_rocof") for c in CONTROLLERS],
         "Monte Carlo mean max RoCoF (100 ms)", "Hz/s"),
        (axes[1, 0], [agg(mc[c], "ss_error") for c in CONTROLLERS],
         "Monte Carlo steady-state frequency error", "Hz"),
    ]
    for ax, vals, title, ylab in panels:
        ax.bar(names, vals, color=cols)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_ylim(47.5, 50.2)
    ax = axes[1, 1]
    ax.bar(["SOC 0.55\n(full 6 kW)", "SOC 0.30 reserve\n(derated 2 kW)"],
           [agg(mc["adaptive"], "nadir"), agg(mc_low, "nadir")],
           color=["#0072b2", "#d55e00"])
    ax.set_ylim(47.5, 50.2)
    ax.set_title("Adaptive nadir vs dispatch SOC (MC mean)")
    ax.set_ylabel("Hz")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"inverter_metrics.{ext}"), dpi=200)
    plt.close(fig)
    print("Wrote results_inverter.csv/.txt and plots to", OUT)


if __name__ == "__main__":
    main()
