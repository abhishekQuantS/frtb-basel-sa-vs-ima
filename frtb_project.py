"""
FRTB Basel — Standardised Approach (SA) vs Internal Models Approach (IMA)
Personal learning project by Abhishek N. Vaishnav (synthetic portfolio).

SA  = Sensitivities-Based Method (SBM delta) + Default Risk Charge (DRC, simplified)
      + Residual Risk Add-On (RRAO, simplified)
IMA = Historical Simulation VaR 99% + Expected Shortfall 97.5% (FRTB),
      stressed ES illustration, backtesting (exceptions, traffic light, Kupiec POF)

IMPORTANT: Synthetic data and illustrative/approximate Basel risk weights.
This is NOT regulatory capital and NOT a bank production model.
Run:  python3 frtb_project.py
Outputs: charts/*.png, results.json, frtb_workbook.xlsx
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats  # only for Kupiec chi-square p-value; fallback if absent
BASE = Path(__file__).resolve().parent
rng = np.random.default_rng(42)
CRORE = 1e7

# ---------------------------------------------------------------- portfolio
# Synthetic, realistic Indian trading-book style portfolio (INR).
# delta sensitivity = INR change in value for the FRTB prescribed shock unit:
#  equity/FX: 1% move in underlying ; IR: 1bp parallel move (DV01-style, signed)
positions = pd.DataFrame([
    # name, asset class, bucket, market value (Cr), sensitivity (INR per shock unit), note
    ("Reliance Industries equity",      "Equity", "Large-cap IN",      8.0,  800_000,  "long equity"),
    ("HDFC Bank equity",                "Equity", "Large-cap IN",      6.0,  600_000,  "long equity"),
    ("Infosys equity",                  "Equity", "Large-cap IN",      4.0,  400_000,  "long equity"),
    ("NIFTY index futures (short hedge)","Equity","Index IN",         -5.0, -500_000,  "short futures hedge"),
    ("Mid-cap equity basket",           "Equity", "Mid-cap IN",        3.0,  300_000,  "long equity"),
    ("7.18% G-Sec 2033",                "InterestRate", "INR govt",   20.0, -135_000,"DV01: -1.35L per +1bp (dur ~6.75)"),
    ("Corporate bond AAA 2029",         "InterestRate", "INR corp",    8.0,  -36_000, "DV01: -36k per +1bp (dur ~4.5)"),
    ("USDINR forward (long USD)",       "FX", "USDINR",                10.0, 1_000_000, "long USD, 1% INR depreciation gain"),
    ("EURINR forward (short EUR)",      "FX", "EURINR",               -2.0,  -200_000, "short EUR"),
    ("Exotic equity-linked note",       "Equity", "Large-cap IN",      1.5,  90_000,   "residual-risk instrument -> RRAO"),
], columns=["position","risk_class","bucket","mv_cr","sensitivity_inr","note"])
positions["mv_inr"] = positions.mv_cr * CRORE

# ------------------------------------------- SA: SBM delta (illustrative)
# Approximate Basel FRTB SBM delta risk weights (illustrative, labelled as such):
#  Equity large-cap ~30%, index ~15%? Basel equity RWs range ~30-70% by bucket;
#  here: large-cap 30%, index 20%, mid-cap 40% (per 100% move => /100 for 1% sens.)
#  IR: prescribed shock ~1.7% rate move scaled -> RW applied to DV01: use
#      capital = |DV01| * shock_bp where shock_bp ~ 170bp? That overstates vs
#      Basel tenor-bucket shocks (~1.7% absolute for INR approx). We use an
#      illustrative 100bp-equivalent: weighted sens = DV01 * 100.
#  FX: Basel RW 15% (per 100% move) => /100 for 1% sens. Actually FRTB FX RW=15%.
RW = {  # multiplier converting sensitivity (per 1% or per 1bp) to weighted sensitivity
    ("Equity","Large-cap IN"): 30.0,   # 30% RW / 1% unit
    ("Equity","Index IN"):     20.0,
    ("Equity","Mid-cap IN"):   40.0,
    ("InterestRate","INR govt"): 100.0, # illustrative 100bp shock
    ("InterestRate","INR corp"): 100.0,
    ("FX","USDINR"): 15.0,              # 15% RW / 1% unit
    ("FX","EURINR"): 15.0,
}
# Correlations (illustrative, Basel-like): equity intra-bucket 0.50, inter-bucket
# gamma 0.30; IR intra 0.70, inter 0.30; FX intra n/a (single per bucket), inter 0.60
CORR = {"Equity": (0.50, 0.30), "InterestRate": (0.70, 0.30), "FX": (0.50, 0.60)}

def sbm_capital(df):
    """Basel SBM aggregation: bucket capital Kb, then risk-class aggregation
    with correlation gamma; floor via sum of positive Kb alternative (simplified)."""
    df = df.copy()
    df["weighted_sens"] = [s * RW[(r, b)] for s, r, b in
                           zip(df.sensitivity_inr, df.risk_class, df.bucket)]
    rows, class_cap = [], {}
    for rc, g in df.groupby("risk_class"):
        rho, gamma = CORR[rc]
        bucket_caps = {}
        for bucket, bg in g.groupby("bucket"):
            ws = bg.weighted_sens.values
            # Kb = sqrt( sum WS^2 + rho * sum_{i!=j} WS_i WS_j ), floored sensibly
            var = float(ws @ ws + rho * (ws.sum()**2 - ws @ ws))
            kb = math.sqrt(max(var, 0.0))
            bucket_caps[bucket] = kb
            rows.append(dict(risk_class=rc, bucket=bucket,
                             net_weighted_sens=ws.sum(), bucket_capital=kb))
        kb = np.array(list(bucket_caps.values()))
        if len(kb) == 1:
            cap = kb[0]
        else:
            var = float(kb @ kb + gamma * (kb.sum()**2 - kb @ kb))
            cap = max(math.sqrt(max(var, 0.0)), 0.0)
            # Basel alternative: sum of positive bucket capitals is the other
            # aggregation scenario; SBM takes max of correlation scenarios.
            # Simplified here: report diversified value, note undiiversified.
        class_cap[rc] = dict(capital=cap, undiversified=float(kb.sum()))
    return df, pd.DataFrame(rows), class_cap

pos_w, bucket_df, class_cap = sbm_capital(positions)
sbm_total = sum(v["capital"] for v in class_cap.values())  # no diversification across classes (Basel)

# ------------------------------------------------ SA: DRC (simplified)
# Jump-to-default: net JTD = MV * (1 - recovery) for long credit; RW by quality.
# Illustrative: G-Sec (sovereign INR) RW 0%? Basel sovereign treatment varies;
# use 0% for INR govt, AAA corporate RW 3%? Basel DRC RW: AAA 0.5%? Use
# labelled illustrative: govt 0%, AAA corp 2% of JTD. Equity JTD excluded here
# (simplified; Basel DRC covers equity too — noted as limitation).
drc_rows = [
    dict(obligor="Government of India (G-Sec)", mv_cr=20.0, recovery=0.40, rw=0.00),
    dict(obligor="AAA corporate issuer",        mv_cr=8.0,  recovery=0.40, rw=0.02),
]
for r in drc_rows:
    r["jtd_inr"] = r["mv_cr"] * CRORE * (1 - r["recovery"])
    r["drc_inr"] = r["jtd_inr"] * r["rw"]
drc_df = pd.DataFrame(drc_rows)
drc_total = float(drc_df.drc_inr.sum())

# ------------------------------------------------ SA: RRAO (simplified)
# Basel RRAO: 1% of notional for exotic underlyings, 0.1% for other residual risks.
rrao_notional = 1.5 * CRORE
rrao_total = 0.01 * rrao_notional
sa_total = sbm_total + drc_total + rrao_total

# ---------------------------------------------------------------- IMA
# Synthetic daily risk-factor returns, 750 days (~3y), correlated.
# Factors: NIFTY, large-cap basket, mid-cap, INR rates (bp change), USDINR, EURINR
N = 750
factor_names = ["NIFTY","LargeCap","MidCap","INR_rates_bp","USDINR","EURINR"]
vols = np.array([0.0095, 0.0110, 0.0140, 4.5, 0.0035, 0.0045])  # daily; rates in bp
corr = np.array([
    [1.00, 0.85, 0.70, -0.20, -0.25, -0.15],
    [0.85, 1.00, 0.65, -0.15, -0.20, -0.10],
    [0.70, 0.65, 1.00, -0.10, -0.15, -0.05],
    [-0.20,-0.15,-0.10,  1.00,  0.30,  0.20],
    [-0.25,-0.20,-0.15,  0.30,  1.00,  0.55],
    [-0.15,-0.10,-0.05,  0.20,  0.55,  1.00],
])
cov = np.outer(vols, vols) * corr
# fat tails: multivariate t (df=6) scaled to preserve covariance approx
df_t = 6
z = rng.multivariate_normal(np.zeros(6), cov, size=N)
w = rng.chisquare(df_t, size=N) / df_t
factors = z / np.sqrt(w)[:, None] * math.sqrt((df_t - 2) / df_t)

# Portfolio daily P&L via sensitivities (delta approximation, INR)
# equity sens per 1% -> per unit return multiply by 100; IR sens per 1bp as-is
eq_sens = {  # INR per 1.0 (100%) return
    "NIFTY": -500_000 * 100,
    "LargeCap": (800_000 + 600_000 + 400_000 + 90_000) * 100,
    "MidCap": 300_000 * 100,
}
pnl = (factors[:,0]*eq_sens["NIFTY"] + factors[:,1]*eq_sens["LargeCap"]
       + factors[:,2]*eq_sens["MidCap"]
       + factors[:,3]*(-135_000 - 36_000)
       + factors[:,4]*(1_000_000*100) + factors[:,5]*(-200_000*100))
loss = -pnl

def var_es(losses, alpha_var=0.99, alpha_es=0.975):
    var = float(np.quantile(losses, alpha_var))
    tail = losses[losses >= np.quantile(losses, alpha_es)]
    es = float(tail.mean())
    return var, es

var99_1d, es975_1d = var_es(loss)
# FRTB IMA: ES with liquidity horizons (10d base for liquid equity/FX/IR in
# simplified form: scale 1d ES by sqrt(10)). Basel uses horizon per risk class
# (10/20/40/60/120d) and partial ES aggregation — simplified & labelled.
es_10d = es975_1d * math.sqrt(10)
var_10d = var99_1d * math.sqrt(10)
# Stressed ES illustration: worst 250-day window ES, scaled; IMA capital uses
# max(current ES, stressed ES) conceptually (plus NMRF/PLA in reality).
stressed = max(var_es(loss[i:i+250])[1] for i in range(0, N-250, 10))
stressed_es_10d = stressed * math.sqrt(10)
ima_capital = max(es_10d, stressed_es_10d)

# Backtesting: last 250 days, 1d VaR99 from expanding prior window (min 250)
exceptions, bt_var, bt_pnl = [], [], []
for t in range(N-250, N):  # last 250 days (Basel traffic-light window)
    v = float(np.quantile(loss[t-250:t], 0.99))
    bt_var.append(v); bt_pnl.append(pnl[t])
    exceptions.append(bool(loss[t] > v))
bt_var, bt_pnl, exceptions = map(np.array, (bt_var, bt_pnl, exceptions))
n_exc, n_bt = int(exceptions.sum()), len(exceptions)
# Basel traffic light (250d, 99%): green 0-4, yellow 5-9, red 10+
zone = "Green" if n_exc <= 4 else ("Yellow" if n_exc <= 9 else "Red")
# Kupiec proportion-of-failures LR test
p, phat = 0.01, n_exc / n_bt
if 0 < n_exc < n_bt:
    lr = -2 * ((n_bt-n_exc)*math.log(1-p) + n_exc*math.log(p)
               - ((n_bt-n_exc)*math.log(1-phat) + n_exc*math.log(phat)))
else:
    lr = 0.0
try:
    kupiec_p = float(1 - stats.chi2.cdf(lr, 1))
except Exception:
    kupiec_p = float("nan")

results = dict(
    portfolio_mv_cr=float(positions.mv_cr.sum()),
    gross_mv_cr=float(positions.mv_cr.abs().sum()),
    sbm_by_class_cr={k: v["capital"]/CRORE for k, v in class_cap.items()},
    sbm_total_cr=sbm_total/CRORE, drc_cr=drc_total/CRORE, rrao_cr=rrao_total/CRORE,
    sa_total_cr=sa_total/CRORE,
    var99_1d_cr=var99_1d/CRORE, es975_1d_cr=es975_1d/CRORE,
    es_10d_cr=es_10d/CRORE, stressed_es_10d_cr=stressed_es_10d/CRORE,
    ima_capital_cr=ima_capital/CRORE,
    backtest_days=n_bt, exceptions=n_exc, zone=zone,
    kupiec_lr=float(lr), kupiec_p=kupiec_p,
    pnl_mean_cr=float(pnl.mean()/CRORE), pnl_std_cr=float(pnl.std()/CRORE),
)
print(json.dumps(results, indent=2))
(BASE / "results.json").write_text(json.dumps(results, indent=2))

# ---------------------------------------------------------------- charts
plt.rcParams.update({"figure.dpi": 150, "font.size": 9})
# 1 SA vs IMA
fig, ax = plt.subplots(figsize=(7,4))
labels = ["SA: SBM\n(delta)", "SA: DRC", "SA: RRAO", "SA total", "IMA ES\n97.5% 10d", "IMA stressed\nES 10d", "IMA capital\n(max)"]
vals = [results["sbm_total_cr"], results["drc_cr"], results["rrao_cr"], results["sa_total_cr"],
        results["es_10d_cr"], results["stressed_es_10d_cr"], results["ima_capital_cr"]]
ax.bar(labels, vals, color=["#2563eb","#7c3aed","#f59e0b","#1e3a8a","#059669","#047857","#064e3b"])
for i,v in enumerate(vals): ax.text(i, v+0.05, f"{v:.2f}", ha="center", fontsize=8)
ax.set_ylabel("Capital (₹ crore)"); ax.set_title("FRTB capital: Standardised Approach vs Internal Models (synthetic portfolio)")
plt.tight_layout(); fig.savefig(BASE/"charts"/"01_sa_vs_ima.png"); plt.close(fig)
# 2 loss distribution with VaR/ES
fig, ax = plt.subplots(figsize=(7,4))
ax.hist(loss/CRORE, bins=50, color="#93c5fd", edgecolor="white")
ax.axvline(var99_1d/CRORE, color="#dc2626", lw=2, label=f"VaR 99% 1d = ₹{var99_1d/CRORE:.2f} Cr")
ax.axvline(es975_1d/CRORE, color="#7c2d12", lw=2, ls="--", label=f"ES 97.5% 1d = ₹{es975_1d/CRORE:.2f} Cr")
ax.set_xlabel("Daily loss (₹ crore)"); ax.set_ylabel("Days")
ax.set_title("Historical simulation loss distribution (750 synthetic days)"); ax.legend()
plt.tight_layout(); fig.savefig(BASE/"charts"/"02_loss_distribution.png"); plt.close(fig)
# 3 backtest
fig, ax = plt.subplots(figsize=(7,4))
days = np.arange(n_bt)
ax.plot(days, bt_pnl/CRORE, color="#2563eb", lw=0.8, label="Daily P&L")
ax.plot(days, -bt_var/CRORE, color="#dc2626", lw=1.2, label="-VaR 99% (1d)")
ax.scatter(days[exceptions], bt_pnl[exceptions]/CRORE, color="red", s=28, zorder=5,
           label=f"Exceptions: {n_exc} ({zone} zone)")
ax.set_xlabel("Backtest day"); ax.set_ylabel("₹ crore")
ax.set_title("VaR backtesting — last 250 days, rolling 250-day VaR"); ax.legend()
plt.tight_layout(); fig.savefig(BASE/"charts"/"03_backtesting.png"); plt.close(fig)
# 4 SBM by class/bucket
fig, ax = plt.subplots(figsize=(7,4))
b = bucket_df.copy(); b["cap_cr"] = b.bucket_capital/CRORE
ax.barh(b.risk_class + " / " + b.bucket, b.cap_cr, color="#2563eb")
for i,v in enumerate(b.cap_cr): ax.text(v+0.02, i, f"{v:.2f}", va="center", fontsize=8)
ax.set_xlabel("Bucket capital (₹ crore)")
ax.set_title("SBM delta bucket capital by risk class (illustrative weights)")
plt.tight_layout(); fig.savefig(BASE/"charts"/"04_sbm_buckets.png"); plt.close(fig)

# ---------------------------------------------------------------- Excel
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
wb = Workbook()
hdr = PatternFill("solid", fgColor="1E3A8A"); hf = Font(color="FFFFFF", bold=True)
def sheet(name, title):
    ws = wb.create_sheet(name) if name != "Summary" else wb.active
    ws.title = name
    ws["A1"] = title; ws["A1"].font = Font(bold=True, size=13)
    ws["A2"] = "Synthetic portfolio • illustrative Basel weights • NOT regulatory capital"
    ws["A2"].font = Font(italic=True, size=9)
    return ws
def table(ws, df, start=4):
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(row=start, column=j, value=c); cell.fill = hdr; cell.font = hf
    for i, (_, r) in enumerate(df.iterrows(), start+1):
        for j, v in enumerate(r, 1):
            ws.cell(row=i, column=j, value=v)
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = 24

ws = sheet("Summary", "FRTB SA vs IMA — Summary (₹ crore)")
summ = pd.DataFrame([
    ("Portfolio gross MV", results["gross_mv_cr"]), ("SBM delta capital", results["sbm_total_cr"]),
    ("DRC (simplified)", results["drc_cr"]), ("RRAO (simplified)", results["rrao_cr"]),
    ("SA total capital", results["sa_total_cr"]), ("VaR 99% 1-day", results["var99_1d_cr"]),
    ("ES 97.5% 1-day", results["es975_1d_cr"]), ("ES 97.5% 10-day", results["es_10d_cr"]),
    ("Stressed ES 10-day", results["stressed_es_10d_cr"]), ("IMA capital (max ES)", results["ima_capital_cr"]),
    ("Backtest exceptions", f"{n_exc} / {n_bt} days — {zone} zone"),
    ("Kupiec LR / p-value", f"{lr:.3f} / {kupiec_p:.3f}"),
], columns=["Metric", "Value (₹ Cr unless stated)"])
table(ws, summ)
ws = sheet("Portfolio_SA", "Portfolio & SBM weighted sensitivities")
table(ws, pos_w.assign(weighted_sens_cr=pos_w.weighted_sens/CRORE)
        [["position","risk_class","bucket","mv_cr","sensitivity_inr","weighted_sens_cr","note"]])
ws = sheet("SBM_Buckets", "SBM bucket & risk-class capital")
table(ws, bucket_df.assign(bucket_capital_cr=bucket_df.bucket_capital/CRORE)
        [["risk_class","bucket","net_weighted_sens","bucket_capital_cr"]])
r = 4 + len(bucket_df) + 2
ws.cell(row=r, column=1, value="Risk-class capital (₹ Cr)").font = Font(bold=True)
for k, v in class_cap.items():
    r += 1; ws.cell(row=r, column=1, value=k); ws.cell(row=r, column=2, value=v["capital"]/CRORE)
    ws.cell(row=r, column=3, value=f"undiversified sum of buckets: {v['undiversified']/CRORE:.3f}")
ws = sheet("DRC_RRAO", "DRC & RRAO (simplified, illustrative)")
table(ws, drc_df.assign(drc_cr=drc_df.drc_inr/CRORE)[["obligor","mv_cr","recovery","rw","jtd_inr","drc_cr"]])
ws.cell(row=9, column=1, value=f"RRAO: 1% x exotic notional ₹1.50 Cr = ₹{rrao_total/CRORE:.3f} Cr")
ws = sheet("IMA_Backtest", "IMA VaR/ES & backtesting (daily, last 250 days)")
bt = pd.DataFrame({"day": np.arange(1, n_bt+1), "pnl_cr": bt_pnl/CRORE,
                   "var99_1d_cr": bt_var/CRORE, "exception": exceptions.astype(int)})
table(ws, bt)
ws = sheet("Assumptions", "Assumptions & limitations")
notes = [
 "Synthetic portfolio and synthetic correlated fat-tailed (Student-t) risk factors, seed 42, 750 days.",
 "SBM risk weights/correlations are approximate/illustrative Basel-like values, not the full Basel tenor-bucket tables.",
 "IR shock simplified to 100bp-equivalent on DV01; vega/curvature charges excluded.",
 "DRC simplified: sovereign INR 0%, AAA corporate 2% of jump-to-default; equity DRC excluded.",
 "RRAO: 1% of exotic notional (Basel exotic rate), single instrument.",
 "IMA ES scaled sqrt(10) for 10-day horizon; Basel uses risk-class liquidity horizons and partial ES — simplified.",
 "No NMRF/SES, PLA test, or capital multiplier; stressed ES = worst 250-day window illustration.",
 "Backtest: rolling 250-day historical VaR 99%, Basel traffic light + Kupiec POF test.",
 "NOT regulatory capital. Personal learning project based on QuintEdge Market Risk Modeling certification.",
]
for i, n in enumerate(notes, 4): ws.cell(row=i, column=1, value=n)
ws.column_dimensions["A"].width = 120
wb.save(BASE / "frtb_workbook.xlsx")
print("Wrote charts, results.json, frtb_workbook.xlsx")
