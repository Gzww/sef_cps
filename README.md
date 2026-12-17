# SEF-CPS: Sampled-Data Energy Firewall and Causal Peak-Shaving Verification Suite

> **Notice:** Provided solely for scientific evaluation and reproducibility verification under [`LICENSE.txt`](LICENSE.txt). Redistribution, derivative works, or unauthorized use prior to formal publication is prohibited.

This repository provides a standalone reference verifier and benchmark gallery for the **Sampled-Data Energy Firewall and Causal Peak-Shaving (`SEF-CPS`)** framework across converter-port saturation, sub-millisecond electromagnetic-transient (`EMT`) validation, and multi-season causal storage holdouts.

---

## 1. Framework Architecture & Representative Results

### 1.1 Multi-Timescale `SEF-CPS` Coordination Architecture
![SEF-CPS Architecture](figures/01_sef_cps_architecture.png)

### 1.2 AC/DC Port Capability-Circle Contraction (`1,999`-Bus Newton–Raphson vs. Thevenin Port Model)
Across 46 bidirectional active-power transfers, native fixed-injection operation remains voltage- and current-feasible at `10/46` points, whereas voltage-regulated reactive support expands feasibility to `40/46` points while contracting deliverable active ceilings (`1.99 MW` local and `9.53 MW` remote RMSE).

![Port Capability Contraction](figures/02_port_capability_contraction.png)

### 1.3 Lower-Layer `SEF`: Causal Circle-Slew Envelope & Nested Interval Projection
Under `165 Mvar / 60 ms` remote reactive ramping and wide-area telemetry outage, remote capability-circle contact drives true DC-supply slew sharply past lagging innovation-trend estimates (`10.4%–10.5%` trip rate under continuous-time pointwise barrier filters), whereas the causal circle-slew upper bound encloses the true slew and contracts the `8 ms` soft energy integral and `0.5 ms` one-step `RK4` hard interval without trips.

![SEF Millisecond Mechanism](figures/03_sef_slew_and_corridor.png)

### 1.4 Unmodified `0.5 ms` Digital Control on the `38`-State `50 us` `SRF-PLL` & `pi`-Cable `EMT` Plant
Across `60` paired severe reactive-slew runs (`15` untouched scenarios per controller at a `10 ms` DC constant), pointwise barriers trip in `15/15` runs, local voltage feedback trips in `1/15` export-blackout surges, and fixed-slew energy filtering trips in `2/15` runs, while unmodified **`SEF`** remains **`0/15` trip-free** (`0.0265 pu` DC-margin MAE and `2.7 mHz` import frequency-nadir MAE).

![50-us EMT Cross-Validation](figures/04_emt_50us_cross_validation.png)

### 1.5 Upper-Layer `CPS`: Knot-Exact Min-Plus Optimal-Face Tube, Pareto Regret, and Stepped-UFLS Sawtooth
Audited across `18` sequentially locked multi-season holdout weeks (`2,016` five-minute blocks per week) against a full-foresight lexicographic oracle, solar-valley pre-depletion under **`CPS`** threads the exact forward–backward min-plus dynamic-programming optimal-face tube and reduces six-week unseen excess energy imbalance by **`76.57%`** (`824.40 -> 193.20 MWh`), while explicitly quantifying its `+122.88%` throughput cost, `+14.69%` common-week minimax regret, `6.25 MWh` two-block cyclic minimax lower bound, and post-commitment stepped load-shedding non-monotonicity.

![CPS Holdout and Theoretical Boundaries](figures/05_cps_holdout_and_boundaries.png)

---

## 2. Quick Start (One-Command Verification)

`run_all_verifications.py` requires only standard scientific Python (`numpy`, `scipy`, `pandas`, `matplotlib`; no commercial solver license needed) and executes all four verification modules in `< 10 s`:

```bash
pip install -r requirements.txt
python run_all_verifications.py
```

### Expected Console Output
```text
[PASS 1/4] Port Calibration (Eq. 1 & Eq. 5): native fixed-(P,Q) = 10/46, PV-to-PQ = 40/46, Thevenin RMSE = (1.99, 9.53) MW, 25-MW deficit block bound = 25.1 ms.
[PASS 2/4] Lower-Layer SEF Live ODE & Paired Audits (Prop. 1 & Thm. 1): HOCBF benchmark trips = 25/240 (10.4%) & 41/390 (10.5%), live demo HOCBF z_min = 0.810 pu (TRIPPED) vs. SEF z_min = 0.888 pu (0 TRIPS).
[PASS 3/4] 38-State 50-us EMT Cross-Validation (Table IV & Fig. 4): HOCBF 15/15 trips, VF 1/15, Fixed-slew SEF 2/15, Proposed SEF 0/15 trips (|dz| MAE = 0.0265 pu, import nadir MAE = 2.7 mHz).
[PASS 4/4] Upper-Layer CPS Holdout & Impossibility Bounds (Prop. 2-3, Thm. 2, Tables V-VI): 2-block minimax floor = 6.25 MWh, 6-wk excess cut = -76.57% (throughput +122.88%, common-wk regret +14.69%), May/Dec 3,210 stress runs = 0 trips & 0 slew misses.
```

---

## 3. Repository Structure
- `run_all_verifications.py` — Standalone equation-matched closed-loop `ODE` simulator and four-pillar benchmark audit script.
- `figures/` — Pre-rendered visual summary plots (`01`–`05`).
- `benchmarks/` — Sanitized benchmark summary tables derived from open-source public datasets (`csiro-energy-systems/Synthetic-NEM-2000bus-Data` and `UNSW-CEEM/NEMOSIS`).
- `outputs/` — Regenerated verification PDFs written by `run_all_verifications.py`.
- `LICENSE.txt` — Evaluation-only license notice.
