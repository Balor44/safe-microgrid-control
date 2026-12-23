"""
Safe energy management for a solar-battery microgrid under forecast uncertainty.

Compares rule-based control, model predictive control (MPC), tabular
Q-learning, and Q-learning with a safety shield, plus an oracle MPC
benchmark that sees the true future. Forecasts are wrong in three ways:
Gaussian, heavy-tailed (Student-t), and outlier (missed cloud events).

Synthetic simulation only. No field data. See README for limitations.
Run: python3 microgrid.py
Outputs: results.csv, results.txt, example_day.png/.svg,
         robustness.png/.svg, metrics.png/.svg
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
H = 24                      # hourly steps
PV_KW = 12.0
BATT_KWH = 24.0
SOC_MIN, SOC_MAX, SOC0 = 0.20, 0.90, 0.55
SOC_RESERVE = 0.30
P_MAX = 6.0                 # kW charge/discharge
EFF = 0.95
BACKUP_MAX = 4.0            # kW diesel / grid backup (undersized on purpose: reserve matters)
C_BACKUP = 0.85             # $/kWh reference price
# Time-of-use backup price ($/kWh): cheap overnight, expensive evening peak.
# Foresight matters because draining the battery in the morning is costly
# if the evening peak then has to be served by backup.
BACKUP_PRICE = np.full(H, 0.55)
BACKUP_PRICE[6:10] = 0.85
BACKUP_PRICE[17:22] = 1.45
C_UNMET = 5.00              # $/kWh penalty
C_CURTAIL = 0.02            # $/kWh
C_DEG = 0.06                # $/kWh battery throughput
ACTIONS = np.arange(-6.0, 7.0, 1.0)  # kW, + discharge, - charge


def nominal_load():
    h = np.arange(H)
    load = (1.2
            + 1.8 * np.exp(-0.5 * ((h - 7) / 1.5) ** 2)
            + 1.2 * np.exp(-0.5 * ((h - 13) / 3.0) ** 2)
            + 3.2 * np.exp(-0.5 * ((h - 19) / 2.0) ** 2))
    return load


def clear_solar(day_factor):
    h = np.arange(H)
    bell = np.where((h >= 6) & (h <= 18),
                    np.clip(np.sin(np.pi * (h - 6) / 12.0), 0, None) ** 1.3, 0.0)
    return PV_KW * day_factor * bell


def make_day(rng):
    """One actual day: solar with correlated cloud dips, load with noise."""
    day_factor = rng.uniform(0.5, 1.0)
    solar = clear_solar(day_factor)
    cloud = np.ones(H)
    c = 1.0
    for t in range(H):
        c = np.clip(c + rng.normal(0, 0.18), 0.25, 1.0)
        cloud[t] = c
    solar = solar * cloud
    load_scale = np.clip(rng.normal(1.0, 0.12), 0.75, 1.3)
    load = nominal_load() * load_scale * rng.normal(1.0, 0.08, H)
    load = np.clip(load, 0.3, None)
    return solar, load, day_factor, load_scale


def make_forecast(rng, day_factor, load_scale, kind):
    """Day-ahead forecast. Controllers using it never see cloud dips."""
    if kind == "gaussian":
        s_err, l_err = rng.normal(0, 0.15), rng.normal(0, 0.10)
    elif kind == "heavy_tail":
        s_err = np.clip(rng.standard_t(3) * 0.12, -0.8, 0.8)
        l_err = np.clip(rng.standard_t(3) * 0.08, -0.6, 0.6)
    elif kind == "outlier":
        if rng.random() < 0.35:      # missed cloud event / load surge day
            s_err, l_err = rng.uniform(0.4, 0.8), rng.uniform(-0.35, -0.15)
        else:
            s_err, l_err = rng.normal(0, 0.08), rng.normal(0, 0.06)
    else:
        raise ValueError(kind)
    solar_f = clear_solar(np.clip(day_factor * (1 + s_err), 0.05, 1.2))
    load_f = nominal_load() * load_scale * (1 + l_err)
    return solar_f, load_f


def feasible_action(soc, a):
    if a > 0:
        a = min(a, (soc - SOC_MIN) * BATT_KWH * EFF)
    elif a < 0:
        a = -min(-a, (SOC_MAX - soc) * BATT_KWH / EFF)
    return float(np.clip(a, -P_MAX, P_MAX))


def step(soc, a, solar, load, price=C_BACKUP):
    # Operating constraint: the battery charges only from solar surplus,
    # never from backup. This prevents cheap-tariff diesel arbitrage from
    # masquerading as renewable energy management.
    if a < 0:
        a = -min(-a, max(0.0, solar - load))
    a = feasible_action(soc, a)
    if a > 0:
        soc_new = soc - a / (BATT_KWH * EFF)
    elif a < 0:
        soc_new = soc + (-a) * EFF / BATT_KWH
    else:
        soc_new = soc
    residual = load - solar - a
    backup = unmet = curtail = 0.0
    if residual > 0:
        backup = min(residual, BACKUP_MAX)
        unmet = residual - backup
    else:
        curtail = -residual
    cost = (backup * price + unmet * C_UNMET
            + curtail * C_CURTAIL + abs(a) * C_DEG)
    return soc_new, a, backup, unmet, curtail, cost


# ---------- MPC: receding-horizon dynamic programming on an SOC grid ----------
SOC_GRID = np.round(np.arange(SOC_MIN, SOC_MAX + 1e-9, 0.01), 2)
_next_idx = np.zeros((len(SOC_GRID), len(ACTIONS)), dtype=int)
_feasible = np.ones((len(SOC_GRID), len(ACTIONS)), dtype=bool)
for i, s in enumerate(SOC_GRID):
    for j, a in enumerate(ACTIONS):
        if a > 0:
            sn = s - a / (BATT_KWH * EFF)
        elif a < 0:
            sn = s + (-a) * EFF / BATT_KWH
        else:
            sn = s
        if sn < SOC_MIN - 1e-9 or sn > SOC_MAX + 1e-9:
            _feasible[i, j] = False
        _next_idx[i, j] = int(np.argmin(np.abs(SOC_GRID - np.clip(sn, SOC_MIN, SOC_MAX))))


def mpc_action(soc, t, solar_f, load_f):
    end = H  # full remaining day; hourly re-planning as forecasts update
    # terminal cost: credit stored energy at its replacement value
    value = -SOC_GRID * BATT_KWH * 0.70
    first_action = 0.0
    for tt in range(end - 1, t - 1, -1):
        residual = load_f[tt] - solar_f[tt] - ACTIONS          # per action
        backup = np.clip(residual, 0, BACKUP_MAX)
        unmet = np.clip(residual - BACKUP_MAX, 0, None)
        curtail = np.clip(-residual, 0, None)
        stage = (backup * BACKUP_PRICE[tt] + unmet * C_UNMET
                 + curtail * C_CURTAIL + np.abs(ACTIONS) * C_DEG)
        reserve_pen = np.clip(SOC_RESERVE - SOC_GRID[_next_idx], 0, None) * BATT_KWH * 0.10
        total = stage[None, :] + reserve_pen + value[_next_idx]
        surplus_f = max(0.0, solar_f[tt] - load_f[tt])
        charge_ok = ACTIONS >= -surplus_f - 1e-9
        total = np.where(_feasible & charge_ok[None, :], total, 1e9)
        best = np.argmin(total, axis=1)
        value = total[np.arange(len(SOC_GRID)), best]
        if tt == t:
            i = int(np.argmin(np.abs(SOC_GRID - soc)))
            first_action = float(ACTIONS[best[i]])
    return first_action


def rule_action(soc, solar, load):
    net = load - solar
    if net < 0:
        return -min(-net, P_MAX)
    return min(net, P_MAX)


# ---------- Tabular Q-learning ----------
def state_idx(t, soc, net):
    soc_bin = min(13, max(0, int((soc - SOC_MIN) / (SOC_MAX - SOC_MIN) * 14)))
    net_bin = int(np.digitize(net, [-5, -2.5, -0.5, 0.5, 2.5, 5]))
    return (t * 14 + soc_bin) * 7 + net_bin


def train_q(episodes=25000, seed=0):
    rng = np.random.default_rng(seed)
    q = np.zeros((H * 14 * 7, len(ACTIONS)))
    for ep in range(episodes):
        eps = max(0.02, 0.30 * (1 - ep / episodes))
        solar, load, _, _ = make_day(rng)
        soc = SOC0
        for t in range(H):
            s = state_idx(t, soc, load[t] - solar[t])
            j = rng.integers(len(ACTIONS)) if rng.random() < eps else int(np.argmax(q[s]))
            soc_new, a, backup, unmet, curtail, cost = step(soc, ACTIONS[j], solar[t], load[t], BACKUP_PRICE[t])
            reward = -cost
            if soc_new < SOC_RESERVE:
                reward -= (SOC_RESERVE - soc_new) * BATT_KWH * 0.10
            if t == H - 1:
                reward += soc_new * BATT_KWH * 0.70
                target = reward
            else:
                s2 = state_idx(t + 1, soc_new, load[t + 1] - solar[t + 1])
                target = reward + 0.95 * np.max(q[s2])
            q[s, j] += 0.10 * (target - q[s, j])
            soc = soc_new
    return q


def shield(soc, a, solar, load):
    """Safety layer over a learned action. Returns (action, intervened)."""
    net = load - solar
    original = a
    # 1. Protect the reserve unless load would otherwise go unmet.
    if a > 0 and net <= BACKUP_MAX:
        max_discharge = max(0.0, (soc - SOC_RESERVE) * BATT_KWH * EFF)
        a = min(a, max_discharge)
    # 2. Prevent unmet load if the battery can cover the shortfall.
    if net - a > BACKUP_MAX:
        a = min(P_MAX, net - BACKUP_MAX)
    # 3. Do not waste large solar surplus while the battery has room.
    if net < -2.0 and soc < SOC_MAX - 0.02:
        a = -min(-net, P_MAX)
    return a, abs(a - original) > 1e-9


def run_day(controller, solar, load, solar_f=None, load_f=None, q=None):
    soc = SOC0
    m = dict(cost=0.0, backup=0.0, unmet=0.0, curtail=0.0,
             throughput=0.0, reserve_hours=0, interventions=0, worst_unmet=0.0)
    trace = dict(soc=[soc], action=[], backup=[], unmet=[])
    for t in range(H):
        if controller == "rule":
            a = rule_action(soc, solar[t], load[t])
        elif controller == "mpc":
            a = mpc_action(soc, t, solar_f, load_f)
        elif controller == "oracle":
            a = mpc_action(soc, t, solar, load)
        elif controller in ("rl", "rl_shield"):
            s = state_idx(t, soc, load[t] - solar[t])
            a = float(ACTIONS[int(np.argmax(q[s]))])
            if controller == "rl_shield":
                a, hit = shield(soc, a, solar[t], load[t])
                m["interventions"] += int(hit)
        else:
            raise ValueError(controller)
        soc, a, backup, unmet, curtail, cost = step(soc, a, solar[t], load[t], BACKUP_PRICE[t])
        m["cost"] += cost
        m["backup"] += backup
        m["unmet"] += unmet
        m["curtail"] += curtail
        m["throughput"] += abs(a)
        m["reserve_hours"] += int(soc < SOC_RESERVE)
        m["worst_unmet"] = max(m["worst_unmet"], unmet)
        trace["soc"].append(soc)
        trace["action"].append(a)
        trace["backup"].append(backup)
        trace["unmet"].append(unmet)
    m["end_soc"] = soc
    return m, trace


def main(n_eval=200):
    print("Training Q-learning (25000 simulated days)...")
    q = train_q()
    controllers = ["rule", "mpc", "rl", "rl_shield", "oracle"]
    labels = {"rule": "Rule-based", "mpc": "MPC", "rl": "Q-learning",
              "rl_shield": "Q-learning + shield", "oracle": "Oracle MPC"}
    kinds = ["gaussian", "heavy_tail", "outlier"]
    rows = []
    for kind in kinds:
        agg = {c: [] for c in controllers}
        for d in range(n_eval):
            rng = np.random.default_rng(10_000 + d)   # same actual days per kind
            solar, load, df, ls = make_day(rng)
            frng = np.random.default_rng(50_000 + d)
            solar_f, load_f = make_forecast(frng, df, ls, kind)
            for c in controllers:
                m, _ = run_day(c, solar, load, solar_f, load_f, q)
                agg[c].append(m)
        for c in controllers:
            ms = agg[c]
            row = {"forecast": kind, "controller": labels[c],
                   "cost_per_day": np.mean([m["cost"] - (m["end_soc"] - SOC0) * BATT_KWH * 0.70 for m in ms]),
                   "cash_cost_per_day": np.mean([m["cost"] for m in ms]),
                   "cost_p90": np.percentile([m["cost"] - (m["end_soc"] - SOC0) * BATT_KWH * 0.70 for m in ms], 90),
                   "backup_kwh": np.mean([m["backup"] for m in ms]),
                   "unmet_kwh": np.mean([m["unmet"] for m in ms]),
                   "curtail_kwh": np.mean([m["curtail"] for m in ms]),
                   "throughput_kwh": np.mean([m["throughput"] for m in ms]),
                   "reserve_hours": np.mean([m["reserve_hours"] for m in ms]),
                   "shield_interventions": np.mean([m["interventions"] for m in ms]),
                   "end_soc": np.mean([m["end_soc"] for m in ms])}
            rows.append(row)
            print(f"{kind:11s} {labels[c]:20s} cost ${row['cost_per_day']:6.2f} "
                  f"p90 ${row['cost_p90']:6.2f} backup {row['backup_kwh']:5.1f} "
                  f"unmet {row['unmet_kwh']:.2f} curtail {row['curtail_kwh']:5.1f} "
                  f"reserve_h {row['reserve_hours']:.1f}")

    with open(os.path.join(OUT, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items()})

    lines = ["Safe microgrid energy management under forecast uncertainty",
             f"Evaluation: {n_eval} unseen simulated days per forecast type; "
             "same actual days across forecast types.",
             "System: 12 kW PV, 24 kWh battery (SOC 0.20-0.90), 6 kW battery "
             "power, 4 kW backup at time-of-use prices ($0.55 overnight, "
             "$0.85 morning, $1.45 evening peak), unmet penalty $5/kWh.",
             "Cost is SOC-adjusted: cash cost minus (end SOC - start SOC) x "
             "24 kWh x $0.70/kWh, so draining the battery is not free.", ""]
    for kind in kinds:
        lines.append(f"Forecast: {kind}")
        for r in rows:
            if r["forecast"] == kind:
                lines.append(
                    f"  {r['controller']:20s} cost ${r['cost_per_day']:.2f}/day "
                    f"(p90 ${r['cost_p90']:.2f})  backup {r['backup_kwh']:.1f} kWh  "
                    f"unmet {r['unmet_kwh']:.2f} kWh  curtail {r['curtail_kwh']:.1f} kWh  "
                    f"throughput {r['throughput_kwh']:.1f} kWh  "
                    f"reserve-breach {r['reserve_hours']:.1f} h/day")
        lines.append("")
    lines.append("Note: rule-based and Q-learning do not use the forecast, so "
                 "their rows repeat across forecast types by construction. "
                 "Oracle MPC sees the true future and is an upper bound, "
                 "not a deployable controller.")
    with open(os.path.join(OUT, "results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- Example day plot (outlier forecast day) ----
    rng = np.random.default_rng(10_007)
    solar, load, df, ls = make_day(rng)
    solar_f, load_f = make_forecast(np.random.default_rng(50_007), df, ls, "outlier")
    _, tr_mpc = run_day("mpc", solar, load, solar_f, load_f, q)
    _, tr_sh = run_day("rl_shield", solar, load, solar_f, load_f, q)
    hours = np.arange(H)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(hours, solar, label="Solar (actual)", color="#e69f00", lw=2)
    axes[0].plot(hours, solar_f, label="Solar (forecast)", color="#e69f00", lw=1.5, ls="--")
    axes[0].plot(hours, load, label="Load (actual)", color="#0072b2", lw=2)
    axes[0].plot(hours, load_f, label="Load (forecast)", color="#0072b2", lw=1.5, ls="--")
    axes[0].bar(hours, tr_sh["backup"], alpha=0.35, color="#d55e00",
                label="Backup (Q-learning + shield)")
    axes[0].set_ylabel("Power (kW)")
    axes[0].legend(ncol=3, fontsize=8, frameon=False)
    axes[0].grid(alpha=0.3)
    axes[0].set_title("Example day: forecast error, dispatch and battery state")
    axes[1].plot(np.arange(H + 1), np.array(tr_mpc["soc"]) * 100,
                 label="SOC, MPC", color="#009e73", lw=2)
    axes[1].plot(np.arange(H + 1), np.array(tr_sh["soc"]) * 100,
                 label="SOC, Q-learning + shield", color="#cc79a7", lw=2)
    axes[1].axhline(SOC_RESERVE * 100, color="grey", ls=":", label="Reserve (30%)")
    axes[1].axhline(SOC_MIN * 100, color="grey", ls="--", label="Minimum (20%)")
    axes[1].set_ylabel("Battery SOC (%)")
    axes[1].set_xlabel("Hour of day")
    axes[1].legend(ncol=4, fontsize=8, frameon=False)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"example_day.{ext}"), dpi=200)
    plt.close(fig)

    # ---- Robustness + metrics plots ----
    order = ["Rule-based", "MPC", "Q-learning", "Q-learning + shield", "Oracle MPC"]
    colors = ["#7f7f7f", "#009e73", "#cc79a7", "#0072b2", "#e69f00"]
    x = np.arange(len(kinds))
    width = 0.16
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, title, ylab in [
            (axes[0], "cost_per_day", "Operating cost by forecast error", "$ / day"),
            (axes[1], "unmet_kwh", "Unmet load by forecast error", "kWh / day")]:
        for i, name in enumerate(order):
            vals = [next(r[key] for r in rows
                         if r["forecast"] == k and r["controller"] == name)
                    for k in kinds]
            ax.bar(x + (i - 2) * width, vals, width, label=name, color=colors[i])
        ax.set_xticks(x, ["Gaussian", "Heavy-tail", "Outlier"])
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"robustness.{ext}"), dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, title, ylab in [
            (axes[0], "backup_kwh", "Backup energy (outlier forecasts)", "kWh / day"),
            (axes[1], "reserve_hours", "Reserve-breach hours (outlier forecasts)", "hours / day")]:
        vals = [next(r[key] for r in rows
                     if r["forecast"] == "outlier" and r["controller"] == name)
                for name in order]
        ax.bar(order, vals, color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"metrics.{ext}"), dpi=200)
    plt.close(fig)
    print("Wrote results.csv, results.txt and plots to", OUT)


if __name__ == "__main__":
    main()
