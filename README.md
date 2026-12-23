# Safe Microgrid Energy Management Under Forecast Uncertainty

When does foresight actually help a solar-battery microgrid, and what
happens when the forecast is wrong in different ways?

Three coupled layers, each with its own simulation and results:

1. **Energy management (dispatch)** — MPC vs rule-based vs
   Q-learning with a safety shield, under forecast uncertainty.
2. **Solar MPPT** — maximum power point tracking under partial
   shading, and what tracker quality does to dispatch cost.
3. **Inverter frequency control** — droop vs virtual inertia vs
   adaptive VSG in a low-inertia islanded microgrid, and how the
   battery reserve set by dispatch limits frequency support.

This simulation compares five controllers on the same 200 unseen days:

- **Rule-based** — charge on solar surplus, discharge on deficit.
- **MPC** — receding-horizon dynamic programming over a battery SOC grid,
  re-planned hourly from a day-ahead forecast.
- **Q-learning** — tabular, trained on 25,000 simulated days, state is
  hour, SOC bin and net-load bin. It never sees the forecast.
- **Q-learning + safety shield** — the learned action is overridden to
  protect a 30% SOC reserve, prevent unmet load when the battery can
  cover it, and avoid wasting large solar surplus.
- **Oracle MPC** — MPC with the true future. An upper bound, not a
  deployable controller.

## System

12 kW PV, 24 kWh battery (SOC 20–90%, 6 kW, 95% efficiency each way),
4 kW backup supply at time-of-use prices ($0.55/kWh overnight,
$0.85 morning, $1.45 evening peak), unmet-load penalty $5/kWh,
battery degradation $0.06/kWh throughput. The battery charges only
from solar surplus, never from backup, so cheap-tariff arbitrage
cannot masquerade as renewable management.

Solar days have correlated cloud dips; load has morning and evening
peaks. Forecasts miss the cloud dips and carry one of three error
types: Gaussian, heavy-tailed (Student-t), or outlier (missed cloud
events on 35% of days).

Cost is SOC-adjusted: cash cost minus
`(end SOC - start SOC) x 24 kWh x $0.70/kWh`, so a controller cannot
look cheap simply by draining the battery.

## Results (200 days per forecast type)

| Forecast | Controller | Cost $/day | Unmet kWh/day | Reserve-breach h/day |
|---|---|---:|---:|---:|
| Gaussian | Rule-based | 29.95 | 0.59 | 11.9 |
| Gaussian | MPC | 27.76 | 0.17 | 7.3 |
| Gaussian | Q-learning | 33.71 | 0.46 | 9.4 |
| Gaussian | Q-learning + shield | 29.45 | 0.14 | 2.6 |
| Gaussian | Oracle MPC | 25.43 | 0.00 | 4.5 |
| Heavy-tail | MPC | 28.20 | 0.20 | 7.5 |
| Outlier | MPC | 28.52 | 0.21 | 7.8 |

Rule-based and Q-learning do not use the forecast, so their rows are
identical across forecast types by construction. Full metrics,
including backup energy, curtailment and throughput, are in
`results.csv` and `results.txt`.

![Example day](example_day.svg)

![Robustness](robustness.svg)

![Metrics](metrics.svg)

## Findings

1. **Foresight helps, forecast quality decides how much.** MPC beats
   the rule-based controller on cost and unmet load, but outlier
   forecast errors erase roughly a third of its cost advantage.
   The oracle gap ($25.43 vs $27.76) is the value of a perfect
   forecast in this system.
2. **The learned controller alone is the worst performer.** Tabular
   Q-learning with a coarse state cannot match a model-based
   controller here. That is reported, not hidden.
3. **The shield rescues the learned controller.** It cuts Q-learning
   cost from $33.71 to $29.45/day, unmet load from 0.46 to
   0.14 kWh/day, and reserve-breach time from 9.4 to 2.6 h/day,
   intervening about 7 times per day. Safety structure, not more
   training, produced most of the gain.
4. **Cheap can mean fragile.** The rule-based controller uses the
   least backup energy but sits below the SOC reserve 11.9 h/day
   and leaves the most load unmet.
5. **Local MPPT fails exactly when shading matters.** P&O and
   Incremental Conductance trap on a local peak in about a quarter
   of random shading patterns; a cheap coarse scan before refining
   never trapped and had the best mean efficiency (0.971).
6. **The reserve is frequency security too.** Adaptive virtual
   inertia cuts below-49.5 Hz events from 100% to 16%, but parking
   the battery at its reserve floor gives most of that back (73%).
   Dispatch and frequency control cannot be sized independently.

## Solar MPPT under partial shading (`mppt.py`)

Partial shading splits the PV power-voltage curve into multiple
peaks, and a local tracker can settle on the wrong one. Compared:
Perturb & Observe, Incremental Conductance, PSO global search +
refine, and hybrid coarse scan + P&O refine. Search energy counts
against efficiency.

| Scenario | P&O | IncCond | PSO | Hybrid scan |
|---|---:|---:|---:|---:|
| Uniform | 0.995 | 0.995 | 0.944 | 0.957 |
| Partial, high-V global peak | 0.998 | 0.996 | 0.979 | 0.976 |
| Severe, low-V global peak | 0.790 trapped | 0.768 trapped | 0.910 | 0.965 |
| Monte Carlo, 100 shading patterns | 0.938 | 0.917 | 0.953 | **0.971** |

Tracking efficiency, harvested over maximum possible energy.
Monte Carlo trapping rate: P&O 23%, IncCond 25%, PSO 2%, hybrid 0%.
Local methods win when there is one peak, because global search
itself costs energy; they fail exactly when shading moves the
global peak away from where they start.

Coupling to dispatch: scaling the dispatch layer's solar input by
mean Monte Carlo efficiency, hybrid tracking (0.971) vs P&O (0.938)
cuts MPC cost from $29.47 to $29.10/day and unmet load by about
12% over 100 days. Tracker quality is a dispatch input, not a
footnote.

![MPPT curves](mppt_curves.svg)

![MPPT efficiency](mppt_efficiency.svg)

## Inverter frequency control (`inverter.py`)

Low-inertia islanded microgrid, 50 Hz, swing-equation model
(H = 2.5 s on 20 kVA), grid-forming battery inverter at the same
+/-6 kW rating as the dispatch layer. Compared: no support, droop,
droop + virtual inertia, and adaptive VSG with secondary integral
restoration (gains scale with RoCoF and SOC headroom).

| Event | No support | Droop | VSG | Adaptive VSG |
|---|---:|---:|---:|---:|
| Load step +3 kW, nadir | 48.49 Hz | 49.45 | 49.50 | **49.58 Hz** |
| Solar drop -4 kW, nadir | 47.86 Hz | 49.27 | 49.33 | **49.46 Hz** |
| Monte Carlo mean nadir, 200 events | 48.61 Hz | 49.50 | 49.54 | **49.62 Hz** |
| Events below 49.5 Hz | 100% | 53% | 42% | **16%** |
| Steady-state error | -1.00 Hz | -0.41 | -0.41 | **-0.02 Hz** |

Coupling to dispatch: at SOC 0.55 the adaptive controller holds
the solar-drop nadir at 49.46 Hz; parked at the 0.30 reserve floor,
with discharge derated to protect the reserve, the nadir degrades
to 48.99 Hz and below-49.5 Hz events jump from 16% to 73%. The
reserve is doing two jobs, energy and frequency security, and
should be sized for both. One event uses only tens of Wh, so power
headroom binds first; sustained secondary restoration must still
be handed back to dispatch.

![Inverter frequency](inverter_frequency.svg)

![Inverter metrics](inverter_metrics.svg)

## Limitations

Synthetic profiles only, no field data. Dispatch is hourly with no
network constraints; MPPT uses a phenomenological multi-peak P-V
model, not single-diode physics, with no temperature or converter
dynamics; frequency control is a single-bus equivalent with no
voltage/reactive-power or switching dynamics. No battery ageing
beyond a throughput cost. Q-learning is tabular with a deliberately
small state; a function-approximation agent with forecast features
is the obvious next step. Prices, penalties and gains are
illustrative.

## Run

```bash
pip install -r requirements.txt
python3 microgrid.py
python3 mppt.py
python3 inverter.py
```

Regenerates all results files and plots. Fixed seeds; evaluation
days are unseen during Q-learning training.

## Related reading

- Parisio, Rikos & Glielmo, model predictive control for microgrid
  energy management.
- Vázquez-Canteli & Nagy, reinforcement learning for demand response
  and energy management (review).
- Alshiekh et al., safe reinforcement learning via shielding.
- Ishaque & Salam, deterministic particle swarm optimization for
  photovoltaic system under partial shading.
- Beck & Hesse, virtual synchronous machine; D'Arco & Suul,
  virtual synchronous machines in islanded microgrids.
