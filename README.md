# Outage-Aware Campus Microgrid Control with Deep Reinforcement Learning

An RL agent decides every hour how to operate a campus solar + battery system:
charge, discharge or idle the battery, and optionally shed non-critical load. It must cut
electricity cost while protecting critical load during grid outages. We implement the
simulator and the DQN family (DQN, Double, Dueling, Prioritized Replay, Lagrangian blackout
constraint) from scratch in PyTorch/NumPy. No external RL library or repository is used.

## 1. Problem and RL formulation
- **Episode:** one day, 24 hourly steps.
- **State (11-dim):** battery level, hour (sin, cos), solar now, 3-hour noisy solar forecast,
  electricity price, load, outage-active flag, noisy outage warning.
- **Actions (6, discrete):** {charge, discharge, idle} x {keep, shed non-critical load}.
- **Reward:** -(grid cost + shedding cost + forced-cut cost + battery wear + lambda * critical-load penalty) / 1000.
  With the constraint enabled, lambda is learned by dual ascent so unserved critical
  energy stays near a budget (kWh/day).
- **Data:** 52,584 hourly solar irradiance (`ALLSKY_SFC_SW_DWN`) and temperature (`T2M`) records from NASA POWER (2018–2023, IIT Jodhpur coordinates `26.47°N, 73.12°E`).
  Train 2018–2021, validation 2022, held-out test 2023.
- **Simulated (assumptions, see `src/env.py`):** battery 400 kWh / 100 kW, PV conversion (`PV_COEF = 0.32`),
  critical (60 kW) and temperature-sensitive non-critical load, time-of-day tariff, outages (30% of days, 2–4 h),
  forecast and warning noise. Outage data is simulated, not measured.

## 2. Installation
Python 3.10+ is recommended (tested on Python 3.13 & 3.15).

    pip install numpy pandas torch matplotlib requests scipy

## 3. Data & Exploratory Data Analysis
`data/solar_hourly.csv` is included. To re-download from NASA POWER or run the full data quality audit, 10-seed statistical evaluation, and sensitivity analysis:

    python src/fetch_data.py
    python src/ds_audit.py

**NASA POWER Data Audit Summary (2018–2023):**
- **Completeness & Alignment:** 52,584 hourly records (0 NaNs after interpolation, 0 negative irradiance values, range `0.0–1085.6 W/m²`, temperature `2.5–46.8 °C`); mean solar peak occurs at `12:00 LST` (`783.3 W/m²`), confirming local timezone alignment.
- **Distribution Shift (Train 2018–2021 vs. Test 2023):** Two-sample KS test shows stationary solar irradiance (`226.4` vs `221.6 W/m²`, $D = 0.0109, p = 0.373$) and mild cooling shift in ambient temperature (`26.6 °C` vs `26.0 °C`, $D = 0.0659, p < 0.001$).
- **Forecast Noise Calibration:** A naive 24-hour persistence forecast on 2023 daytime hours (`>50 W/m²`) yields `7.9%` median APE (`15.3%` MAPE), closely matching the simulator's `10%` Gaussian forecast noise assumption.

## 4. Quick start

    python src/test_baselines.py             # idle / rule / oracle on the test year
    python src/ds_audit.py                   # NASA POWER EDA, 10-seed CIs, Wilcoxon test & sensitivity sweep

## 5. Reproduce training and results
All commands run from the repository root.

    # single model
    python src/train.py --name full --double --dueling --per --seed 0

    # ablation: vanilla, double, dueling, per, full  x  3 seeds
    python src/run_ablation.py 0 1 2

    # blackout-constrained agent (3 seeds)
    for s in 0 1 2; do python src/train.py --name constrained --double --dueling --per --constrained --seed $s; done
    for s in 0 1 2; do python src/train.py --name constrained_v2 --double --dueling --per --constrained --lam_max 5 --budget 0.5 --eta 0.05 --seed $s; done

    # final tables and figures (test year 2023)
    python src/ablation_table.py
    python src/ablation_table.py --best
    python src/make_plots.py

Trained models, training logs, and figures are stored in `results/`.
Approximate runtime: ~1.5 minutes per 3,000-episode training run on CPU.

## 6. Baselines
- **idle:** never uses the battery.
- **rule:** hand-written policy (sell at peak, store spare sun, keep a 30% reserve, shed during blackouts).
- **oracle:** perfect-foresight dynamic programming for each test day. It is an upper-bound
  benchmark, not our agent, and uses information the agent never sees.

## 7. Results

### A. Ablation Study (Test Year 2023, 200 scenarios, 3 seeds, mean ± std)
"Gap closed" = (agent - rule) / (oracle - rule).

| Method | Return | Cost (Rs/day) | Unserved critical (kWh/day) | Gap closed |
|---|---|---|---|---|
| rule | -14.80 | 14744 | 0.30 | 0% |
| oracle | -11.77 | 11772 | 0.00 | 100% |
| DQN | -12.44 +- 0.07 | 12319 | 0.60 | 78.0% +- 2.4 |
| + Double | -12.36 +- 0.09 | 12272 | 0.44 | 80.6% +- 2.9 |
| + Dueling | -12.41 +- 0.13 | 12308 | 0.50 | 79.0% +- 4.3 |
| + PER | -12.65 +- 0.10 | 12486 | 0.82 | 71.1% +- 3.3 |
| Dueling Double DQN + PER (full) | -12.39 +- 0.09 | 12240 | 0.74 | 79.7% +- 2.9 |
| constrained (final ckpt) | -13.02 +- 0.39 | 12683 | 1.67 | 59.0% +- 12.9 |
| constrained (best-val ckpt) | -12.82 +- 0.23 | 12721 | 0.48 | 65.5% +- 7.6 |
| constrained_v2 | -12.70 +- 0.13 | 12600 | 0.50 | 69.4% +- 4.4 |

### B. 10-Seed Statistical Evaluation & Zero-Shot Sensitivity Sweep (`src/ds_audit.py`, 200 Test Scenarios)
- **10-Seed Dueling Double DQN + PER:** Daily cost **Rs 12,764 ± 180** (95% CI: `[12,636, 12,893]`) vs. Rule **Rs 15,021/day** (**15.0% cost reduction**, paired Wilcoxon signed-rank test across 200 scenarios: $p = 2.22 \times 10^{-34}$), closing **60.3% ± 7.7%** (95% CI: `[54.8%, 65.8%]`) of the rule-to-oracle gap (`3.81 ± 0.86` vs `2.70 kWh/day` unserved critical load).
- **Zero-Shot Sensitivity Transfer:** Policy trained on nominal parameters (`PV=0.32, Outage=0.30, 1.0x Tariff`) consistently outperforms the rule baseline without retraining across low solar (`PV=0.24`: **+7.9%** savings), high solar (`PV=0.40`: **+23.9%** savings), frequent outages (`Outage=0.50`: **+18.1%** savings), and `1.5x` peak tariffs (**+17.5%** savings).

![ablation](results/fig_ablation.png)
![policy](results/fig_policy.png)

**Findings.** All unconstrained agents beat the rule baseline (15–17% lower cost, statistically significant at $p < 10^{-30}$) while leaving slightly more critical load unserved during unwarned evening outages. In `constrained` (v1), dual ascent saturated $\lambda$ at its cap due to $\epsilon$-greedy exploration noise; `constrained_v2` (`budget=0.5`, `eta=0.05`) stabilized training variance (`±0.13` vs `±0.39` return std) and reduced unserved critical load to `0.50 kWh/day` while still closing `69.4%` of the oracle gap.

## 8. Repository layout
    src/env.py             simulator (MicrogridEnv)
    src/dqn.py             our DQN: Q-network, replay buffers, Double / Dueling / PER
    src/train.py           training script (flags for each variant and the constraint)
    src/baselines.py       idle, rule and oracle policies, evaluation harness
    src/ds_audit.py        NASA POWER EDA, KS shift test, 10-seed CIs, Wilcoxon & sensitivity sweep
    src/ablation_table.py  test-year tables      src/make_plots.py   figures
    src/fetch_data.py      NASA POWER download   results/            models (.pt), logs (.json), figures (.png)

## 9. Limitations
Outages, load, tariff and battery/PV parameters are simulated assumptions for a single site; solar irradiance is satellite-derived on a coarse grid (`0.5° x 0.625°`); noisy outage warnings (`70%` recall, `10%` false alarm) limit zero-outage guarantees without stronger reserve constraints.