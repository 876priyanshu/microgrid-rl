<div align="center">

# Outage-Aware Campus Microgrid Control with Deep Reinforcement Learning

**From-scratch PyTorch/NumPy Deep RL framework for hourly solar-plus-battery dispatch and load shedding under stochastic grid blackouts**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-From_Scratch_DQN-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Data](https://img.shields.io/badge/NASA_POWER-52%2C584_Hourly_Records-0B3D91)](https://power.larc.nasa.gov/)
[![Statistical Test](https://img.shields.io/badge/Wilcoxon_p-2.22e--34-2EA44F)](#5-empirical-results--statistical-validation)

[Overview](#1-problem--rl-formulation) · [Architecture](#2-mdp--agent-architecture) · [Data Audit](#3-nasa-power-data-audit-20182023) · [Baselines](#4-baselines) · [Results](#5-empirical-results--statistical-validation) · [Reproducibility](#6-installation--reproducibility) · [Limitations](#8-limitations)

</div>

---

> [!IMPORTANT]
> **Headline Result:** Implemented the campus microgrid simulator and full DQN family (**DQN, Double, Dueling, Prioritized Experience Replay, and Lagrangian blackout constraints**) from scratch in PyTorch/NumPy with zero external RL libraries. Across **10 random seeds** and **200 held-out 2023 test scenarios**, `Dueling Double DQN + PER` cuts daily electricity cost by **15.0%** (**Rs 12,764 ± 180/day** vs. **Rs 15,021/day** rule baseline; paired Wilcoxon $p = 2.22 \times 10^{-34}$), closing **60.3% ± 7.7%** of the rule-to-oracle gap (**79.7% ± 2.9%** in 3-seed ablations) and retaining **+7.9% to +23.9%** savings under zero-shot solar, outage, and peak-tariff shifts.

---

## 1. Problem & RL Formulation

An RL agent decides every hour how to operate a campus solar-plus-battery microgrid—choosing whether to **charge, discharge, or idle** the battery and whether to **keep or shed non-critical load**—to minimize operating electricity cost while protecting critical load during unscheduled grid outages.

| Component | Specification |
| :--- | :--- |
| **Episode Horizon** | One full day ($T = 24$ hourly decision steps) |
| **State Space ($\mathbb{R}^{11}$)** | Battery SoC, cyclical hour $(\sin, \cos)$, current solar irradiance, 3-hour noisy solar forecast, electricity tariff, campus load, outage-active flag, noisy outage warning |
| **Action Space (6 Discrete)** | $\{\text{charge}, \text{discharge}, \text{idle}\} \times \{\text{keep}, \text{shed non-critical load}\}$ |
| **Reward Function** | $-(\text{grid cost} + \text{shedding cost} + \text{forced-cut cost} + \text{battery wear} + \lambda \cdot \text{critical-load penalty}) / 1000$. With the constraint enabled, $\lambda$ is updated via dual ascent to keep unserved critical energy near a target budget (kWh/day) |
| **Meteorological Data** | **52,584** hourly solar irradiance (`ALLSKY_SFC_SW_DWN`) and temperature (`T2M`) records from NASA POWER (`2018–2023`, IIT Jodhpur: `26.47°N, 73.12°E`). Split: **Train `2018–2021`**, **Validation `2022`**, **Held-out Test `2023`** |
| **Simulated Assumptions (`src/env.py`)** | `400 kWh / 100 kW` battery, `PV_COEF = 0.32`, `60 kW` critical load + temperature-sensitive non-critical load, time-of-day tariff, stochastic outages (`30%` of days, `2–4 h`), and forecast/warning noise *(outages are simulated, not measured)* |

---

## 2. MDP & Agent Architecture

```mermaid
flowchart LR
    A[NASA POWER Hourly Data<br/>2018–2023 • 52,584 Records] --> B[MicrogridEnv Simulator<br/>24-Step Hourly MDP]
    B -->|11-Dim State s_t| C[Dueling Q-Network<br/>Shared Trunk → Value & Advantage]
    C -->|6 Discrete Actions a_t| B
    B -->|Transition s_t, a_t, r_t, s_t+1| D[Prioritized Replay Buffer<br/>TD-Error Sampling + IS Weights]
    D -->|Mini-Batch| E[Double DQN Target + Huber Loss<br/>Optional Dual Ascent λ]
    E --> C
```

---

## 3. NASA POWER Data Audit (`2018–2023`)

`data/solar_hourly.csv` is bundled in the repository and audited end-to-end via `src/ds_audit.py`:

| Audit Dimension | Empirical Finding | Implication |
| :--- | :--- | :--- |
| **Completeness & Alignment** | **52,584** hourly records (`0` NaNs after interpolation, `0` negative irradiance values, range `0.0–1085.6 W/m²`, temperature `2.5–46.8 °C`); mean solar peak occurs at **12:00 LST** (`783.3 W/m²`) | Confirms zero `-999` fill-value leakage and exact local timezone alignment with time-of-day tariffs |
| **Train/Test Shift (KS Test)** | Two-sample KS test (`2018–2021` vs. `2023`): solar irradiance is stationary (`226.4` vs. `221.6 W/m²`, $D = 0.0109, p = 0.373$); mild cooling shift in ambient temperature (`26.6 °C` vs. `26.0 °C`, $D = 0.0659, p < 0.001$) | Validates stationarity of solar dynamics while testing load generalization under cooler 2023 temperatures |
| **Forecast Noise Calibration** | Naive 24-hour persistence forecast on 2023 daytime hours (`>50 W/m²`) yields **7.9% median APE** (`15.3%` MAPE) | Directly validates the simulator's `10%` Gaussian solar forecast noise assumption |

---

## 4. Baselines

* **`idle`:** Never charges or discharges the battery.
* **`rule`:** Hand-crafted heuristic policy (sells during evening peak, stores surplus solar, preserves a 30% battery reserve, and sheds non-critical load during blackouts).
* **`oracle`:** Perfect-foresight dynamic programming solver computed per test day—serves strictly as a theoretical upper bound using future information the RL agent never observes.

---

## 5. Empirical Results & Statistical Validation

### A. Ablation Study (Test Year 2023, 200 Scenarios, 3 Seeds, Mean ± Std)

$$\text{Gap closed} = \frac{\text{agent} - \text{rule}}{\text{oracle} - \text{rule}}$$

| Method | Return *(Mean ± Std)* | Cost *(Rs/day)* | Unserved Critical *(kWh/day)* | Gap Closed |
| :--- | :---: | :---: | :---: | :---: |
| **`rule`** *(Heuristic Baseline)* | -14.80 | 14,744 | 0.30 | 0.0% |
| **`oracle`** *(DP Upper Bound)* | -11.77 | 11,772 | 0.00 | 100.0% |
| **DQN** *(Vanilla)* | -12.44 ± 0.07 | 12,319 | 0.60 | 78.0% ± 2.4% |
| **+ Double** | -12.36 ± 0.09 | 12,272 | 0.44 | 80.6% ± 2.9% |
| **+ Dueling** | -12.41 ± 0.13 | 12,308 | 0.50 | 79.0% ± 4.3% |
| **+ PER** | -12.65 ± 0.10 | 12,486 | 0.82 | 71.1% ± 3.3% |
| **Dueling Double DQN + PER (`full`)** | **-12.39 ± 0.09** | **12,240** | 0.74 | **79.7% ± 2.9%** |
| `constrained` *(final ckpt)* | -13.02 ± 0.39 | 12,683 | 1.67 | 59.0% ± 12.9% |
| `constrained` *(best-val ckpt)* | -12.82 ± 0.23 | 12,721 | 0.48 | 65.5% ± 7.6% |
| **`constrained_v2`** *($\lambda_{\max}=5, \text{budget}=0.5, \eta=0.05$)* | -12.70 ± 0.13 | 12,600 | **0.50** | **69.4% ± 4.4%** |

### B. 10-Seed Statistical Evaluation & Zero-Shot Sensitivity Sweep (`src/ds_audit.py`, 200 Test Scenarios)

* **10-Seed `Dueling Double DQN + PER`:** Daily cost **Rs 12,764 ± 180** (`95% CI: [12,636, 12,893]`) vs. Rule **Rs 15,021/day** (**15.0% cost reduction**; paired Wilcoxon signed-rank test across 200 scenarios: **$p = 2.22 \times 10^{-34}$**), closing **60.3% ± 7.7%** (`95% CI: [54.8%, 65.8%]`) of the rule-to-oracle gap (`3.81 ± 0.86` vs. `2.70 kWh/day` unserved critical load).
* **Zero-Shot Sensitivity Transfer (No Retraining):**

| Shifted Environment Regime | Relative Cost Savings vs. Rule Baseline |
| :--- | :---: |
| **Low Solar Capacity** (`PV = 0.24`) | **+7.9%** |
| **High Solar Capacity** (`PV = 0.40`) | **+23.9%** |
| **Frequent Outages** (`Outage Prob = 0.50`) | **+18.1%** |
| **High Peak Tariff** (`1.5× Evening Price`) | **+17.5%** |

### C. Key Findings

All unconstrained agents beat the rule baseline (**15–17% lower cost**, statistically significant at $p < 10^{-30}$) while leaving slightly more critical load unserved during unwarned evening outages. In `constrained (v1)`, dual ascent saturated $\lambda$ at its cap due to $\epsilon$-greedy exploration noise; `constrained_v2` (`budget=0.5`, `eta=0.05`) stabilized training variance (`±0.13` vs. `±0.39` return std) and reduced unserved critical load to **0.50 kWh/day** while still closing **69.4%** of the oracle gap.

<p align="center">
  <img src="results/fig_ablation.png" width="48%" alt="Ablation Comparison" />
  <img src="results/fig_policy.png" width="48%" alt="Hourly Dispatch Policy" />
</p>

---

## 6. Installation & Reproducibility

Python 3.10+ is recommended (tested on Python 3.13 & 3.15). All commands run from the repository root (`~1.5 min` per 3,000-episode run on CPU):

```bash
# 1. Install minimal dependencies
pip install numpy pandas torch matplotlib requests scipy

# 2. Quick start: evaluate baselines and run full EDA + 10-seed statistical audit
python src/fetch_data.py                 # optional: re-download NASA POWER CSV
python src/test_baselines.py             # idle / rule / oracle on test year 2023
python src/ds_audit.py                   # NASA POWER EDA, 10-seed CIs, Wilcoxon & sensitivity sweep

# 3. Reproduce training runs
python src/train.py --name full --double --dueling --per --seed 0
python src/run_ablation.py 0 1 2         # vanilla, double, dueling, per, full x 3 seeds

# 4. Blackout-constrained agents (3 seeds)
for s in 0 1 2; do python src/train.py --name constrained --double --dueling --per --constrained --seed $s; done
for s in 0 1 2; do python src/train.py --name constrained_v2 --double --dueling --per --constrained --lam_max 5 --budget 0.5 --eta 0.05 --seed $s; done

# 5. Regenerate final test-year tables and figures (saved in results/)
python src/ablation_table.py
python src/ablation_table.py --best
python src/make_plots.py
```

---

## 7. Repository Layout

```text
microgrid-rl/
├── data/
│   └── solar_hourly.csv        # 52,584 hourly NASA POWER records (2018–2023)
├── src/
│   ├── env.py                  # MicrogridEnv simulator (24-step MDP, tariffs & outages)
│   ├── dqn.py                  # Custom PyTorch Q-network, replay buffers, Double/Dueling/PER
│   ├── train.py                # Training CLI with flags for each variant and Lagrangian constraint
│   ├── baselines.py            # Idle, rule, and DP oracle policies + evaluation harness
│   ├── ds_audit.py             # NASA POWER EDA, KS shift test, 10-seed CIs, Wilcoxon & sensitivity sweep
│   ├── ablation_table.py       # Test-year (2023) multi-seed benchmark table generator
│   ├── make_plots.py           # Training curves and hourly dispatch figures
│   └── fetch_data.py           # NASA POWER API download script
└── results/                    # Saved PyTorch checkpoints (.pt), logs (.json), figures (.png)
```

---

## 8. Limitations

* **Simulated Domain Assumptions:** Outages, campus load, tariff tiers, and battery/PV parameters are simulated assumptions for a single site rather than metered utility telemetry.
* **Spatial Resolution & Warning Noise:** Solar irradiance is satellite-derived on a coarse grid (`0.5° × 0.625°`), and noisy outage warnings (`70%` recall, `10%` false alarm) limit zero-outage guarantees without stronger reserve constraints.