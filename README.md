# FRTB Basel Project — Standardised Approach vs Internal Models Approach

**By Abhishek N. Vaishnav** · Personal learning project building on the QuintEdge
Market Risk Modeling certification · Synthetic portfolio · **Not regulatory capital**

## What I built
A runnable Python implementation of the two Basel FRTB (Fundamental Review of
the Trading Book) market-risk capital approaches on one synthetic but realistic
Indian multi-asset trading-book portfolio (gross market value ₹67.5 crore):
large-cap equities, a short NIFTY futures hedge, a mid-cap basket, a 7.18%
G-Sec, an AAA corporate bond, USDINR/EURINR forwards, and one exotic
equity-linked note (for residual risk).

**Standardised Approach (SA)**
- **Sensitivities-Based Method (SBM), delta only:** sensitivities per risk class
  (equity / interest rate / FX), illustrative Basel-like risk weights
  (equity large-cap 30%, index 20%, mid-cap 40%, FX 15%, IR 100bp-equivalent
  shock on DV01), intra-bucket correlations, inter-bucket aggregation, and no
  diversification benefit across risk classes (as in Basel).
- **Default Risk Charge (DRC, simplified):** jump-to-default = MV × (1 − recovery),
  illustrative weights (INR sovereign 0%, AAA corporate 2%).
- **Residual Risk Add-On (RRAO, simplified):** 1% of the exotic note's notional
  (Basel exotic-underlying rate).

**Internal Models Approach (IMA)**
- 750 synthetic days of correlated, fat-tailed (Student-t) risk-factor returns
  (NIFTY, large-cap, mid-cap, INR rates in bp, USDINR, EURINR); portfolio P&L
  via delta sensitivities.
- **Historical Simulation VaR 99%** and **Expected Shortfall 97.5%** (the FRTB
  IMA tail measure, replacing VaR), 10-day horizon scaling (√10, simplified),
  and a **stressed ES** illustration (worst 250-day window); IMA capital taken
  as the higher of current and stressed ES.
- **Backtesting:** rolling 250-day VaR over the last 250 days, Basel traffic-light
  zones, and the Kupiec proportion-of-failures test.

## Results (actual output of `frtb_project.py`, seed 42)

| Measure | ₹ crore |
|---|---:|
| SBM delta — Equity | 5.53 |
| SBM delta — Interest Rate | 1.50 |
| SBM delta — FX | 1.70 |
| **SBM total** | **8.73** |
| DRC (simplified) | 0.10 |
| RRAO (simplified) | 0.02 |
| **SA total capital** | **8.84** |
| VaR 99%, 1-day | 0.64 |
| ES 97.5%, 1-day | 0.64 |
| ES 97.5%, 10-day | 2.01 |
| Stressed ES, 10-day | 2.17 |
| **IMA capital (max of ES / stressed ES)** | **2.17** |
| Backtest exceptions | **1 / 250 days — Green zone** |
| Kupiec test | LR = 1.18, p = 0.28 (do not reject model) |

**Reading the result:** SA capital (₹8.84 Cr) is about **4× IMA capital
(₹2.17 Cr)** on this portfolio. That gap is the point of the exercise: the SA
applies prescribed shocks and limited diversification (none across risk
classes), so the short NIFTY hedge and cross-asset offsets earn far less
recognition than in the IMA, where the full joint loss distribution — including
correlations and hedging — drives ES. It is also why banks invest in IMA
approval, and why FRTB added the P&L attribution (PLA) test and
non-modellable risk factor (NMRF) charges to stop models understating risk.

Charts: `charts/01_sa_vs_ima.png`, `02_loss_distribution.png`,
`03_backtesting.png`, `04_sbm_buckets.png`. Workbook: `frtb_workbook.xlsx`
(Summary, Portfolio_SA, SBM_Buckets, DRC_RRAO, IMA_Backtest, Assumptions).

## How to run
```bash
pip install numpy pandas matplotlib openpyxl scipy
python3 frtb_project.py   # prints results, writes charts/, results.json, frtb_workbook.xlsx
```

## Basel references (concepts implemented)
- BCBS, *Minimum capital requirements for market risk* (FRTB, 2016; revised 2019):
  SA = SBM (delta/vega/curvature) + DRC + RRAO; IMA = ES 97.5% with liquidity
  horizons (10–120 days by risk class), stressed-period calibration, PLA test,
  backtesting, NMRF stressed capital add-on.
- Backtesting traffic light (99% VaR, 250 days): Green 0–4, Yellow 5–9, Red 10+
  exceptions. Kupiec (1995) proportion-of-failures likelihood-ratio test.

## Assumptions & limitations (read before quoting numbers)
- **Synthetic data throughout** — invented portfolio, invented returns; no
  employer or client data, no bank production model.
- SBM risk weights/correlations are **approximate/illustrative**, not the full
  Basel tenor-bucket tables; IR shock simplified to 100bp-equivalent on DV01;
  **vega and curvature charges excluded**.
- DRC simplified (equity DRC excluded); RRAO single instrument.
- IMA horizon scaling uses √10 for all classes; Basel uses risk-class liquidity
  horizons and partial-ES aggregation. No NMRF/SES, PLA test, or multiplier.
- **This is a learning project, not regulatory capital** and not investment advice.

## What I learned
How SA and IMA can disagree by multiples on the same book; why ES 97.5%
captures tail shape better than VaR 99%; how bucket correlations decide how
much hedging benefit the SA recognises; and how backtesting + Kupiec turn
"the model feels right" into a testable claim.
