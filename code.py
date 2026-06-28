# ==========================================
# PREMIER CARDMEMBER PROFITABILITY FRAMEWORK
# ==========================================
# Place this script in the same folder as:
#   - customer_data.xlsx
#   - submission_template.xlsx
# Output: final_submission.xlsx (same folder)
# ==========================================

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings("ignore")


# ==========================================
# CONFIG — edit filenames here if needed
# ==========================================

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_FILE       = os.path.join(BASE_DIR, "customer_data.xlsx")
TEMPLATE_FILE   = os.path.join(BASE_DIR, "submission_template.xlsx")
OUTPUT_FILE     = os.path.join(BASE_DIR, "final_submission.xlsx")

REQUIRED_FEATURES = [f"f{i}" for i in range(1, 24)]

REVENUE_COLS = [
    "Spend_Value",
    "Revolve_Value",
    "Engagement_Value",
    "Relationship_Value",
]
COST_COLS = [
    "Rewards_Cost",
    "Benefits_Cost",
    "Risk_Cost",
    "Churn_Cost",
]


# ==========================================
# 1. LOAD DATA
# ==========================================

print("=" * 55)
print("  PREMIER CARDMEMBER PROFITABILITY FRAMEWORK")
print("=" * 55)

for path, label in [(DATA_FILE, "customer_data.xlsx"),
                    (TEMPLATE_FILE, "submission_template.xlsx")]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\nCannot find '{label}' in:\n  {BASE_DIR}\n"
            "Make sure the file is in the same folder as this script."
        )

print(f"\n[1/7] Loading data from: {BASE_DIR}")
df = pd.read_excel(DATA_FILE)
print(f"      Customer dataset : {df.shape[0]:>10,} rows × {df.shape[1]} columns")


# ==========================================
# 2. VALIDATION & CLEANING
# ==========================================

print("\n[2/7] Validating and cleaning ...")

# Check all required columns exist
missing_cols = set(REQUIRED_FEATURES) - set(df.columns)
if missing_cols:
    raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

# Fill nulls
null_counts = df[REQUIRED_FEATURES].isnull().sum()
total_nulls = null_counts.sum()
if total_nulls > 0:
    print(f"      Null values found and filled with 0:")
    for col, n in null_counts[null_counts > 0].items():
        print(f"        {col}: {n:,} nulls")
    df[REQUIRED_FEATURES] = df[REQUIRED_FEATURES].fillna(0)
else:
    print("      No null values found.")

# Clip f11 (risk score) strictly to [0, 1]
out_of_range = (~df["f11"].between(0, 1)).sum()
if out_of_range > 0:
    print(f"      WARNING: f11 had {out_of_range:,} values outside [0,1] — clipped.")
df["f11"] = df["f11"].clip(0, 1)

# Winsorize heavy-tailed features at 99th percentile
# Prevents one extreme member from compressing all others
WINSOR_FEATURES = [
    "f1", "f4", "f5", "f6", "f7",
    "f8", "f9", "f10", "f17", "f18", "f21"
]
print("      Winsorizing at 99th percentile:")
for col in WINSOR_FEATURES:
    cap = df[col].quantile(0.99)
    clipped = (df[col] > cap).sum()
    df[col] = df[col].clip(upper=cap)
    if clipped > 0:
        print(f"        {col}: {clipped:,} values capped at {cap:,.0f}")

print("      Cleaning complete.")


# ==========================================
# 3. INTERACTION TERMS
# ==========================================
# Captures combined effects the linear formula misses:
#   - A high spender who rarely redeems is more profitable
#     than one who earns and burns constantly
#   - A high revolve balance is only valuable when the member is low-risk
#   - Engagement multiplies spend value (better retention, loyalty)

print("\n[3/7] Computing interaction terms ...")

raw = df.copy()

# Spend net of redemption pressure
# Ratio of spend to (spend + points redeemed) — ranges 0 to 1
raw["Spend_x_NoRedemption"] = (
    raw["f5"] * (raw["f5"] / (raw["f5"] + raw["f21"] + 1))
)

# Revolve quality: high balance × high safety (f11 close to 1 = safe)
raw["Revolve_x_Safety"] = raw["f1"] * raw["f11"]

# Engagement amplifier: engaged high-spenders have higher lifetime value
engagement_sum = raw["f12"] + raw["f22"] + raw["f23"]
raw["Spend_x_Engagement"] = raw["f5"] * engagement_sum


# ==========================================
# 4. SCORE COMPONENTS  (on raw data — NOT normalized)
# ==========================================
# Normalization happens AFTER scoring.
# Applying MinMaxScaler before the formula would corrupt
# f11's [0,1] semantics inside the risk term.

print("[4/7] Computing score components ...")

# --- Revenue ---
raw["Spend_Value"] = (
    0.30 * raw["f5"]
    + 0.10 * (raw["f6"] + raw["f7"] + raw["f8"] + raw["f9"] + raw["f10"])
    + 0.05 * raw["Spend_x_NoRedemption"]
)

raw["Revolve_Value"] = (
    0.20 * raw["f1"]
    + 0.05 * raw["Revolve_x_Safety"]
)

raw["Engagement_Value"] = (
    0.10 * engagement_sum
    + 0.03 * raw["Spend_x_Engagement"]
)

raw["Relationship_Value"] = 0.05 * (raw["f19"] + raw["f20"])

# --- Cost ---
raw["Rewards_Cost"]  = 0.10 * (raw["f4"] + raw["f21"])
raw["Benefits_Cost"] = 0.15 * (raw["f13"] + raw["f14"] + raw["f15"] + raw["f16"])
raw["Risk_Cost"]     = 0.15 * (raw["f17"] + raw["f18"]) * (1 - raw["f11"])
raw["Churn_Cost"]    = 0.05 * (raw["f2"] + raw["f3"])

# --- Raw profitability ---
raw["Raw_Score"] = (
    raw[REVENUE_COLS].sum(axis=1)
    - raw[COST_COLS].sum(axis=1)
)


# ==========================================
# 5. NORMALIZE & RANK
# ==========================================

print("[5/7] Normalizing and ranking ...")

# Normalize raw score to [0, 1] for interpretability
scaler = MinMaxScaler()
raw["Profitability"] = scaler.fit_transform(raw[["Raw_Score"]])

# Identify break-even point
n_negative  = (raw["Raw_Score"] < 0).sum()
n_total     = len(raw)
breakeven_rank = (raw["Raw_Score"] >= 0).sum()
print(f"      Net-negative members : {n_negative:>10,} of {n_total:,} ({n_negative/n_total:.1%})")
print(f"      Break-even rank      : ~{breakeven_rank:>9,}")
print(f"      Raw score range      : [{raw['Raw_Score'].min():>10,.0f},  {raw['Raw_Score'].max():,.0f}]")

# Sort with tiebreaker to guarantee unique integer ranks 1..N
# Primary   : Profitability (desc) — overall score
# Tiebreak 1: f5 total spend (desc) — higher spender wins ties
# Tiebreak 2: f11 risk score (desc) — safer member wins remaining ties
raw_sorted = raw.sort_values(
    ["Profitability", "f5", "f11"],
    ascending=[False, False, False]
).reset_index(drop=True)

raw_sorted["Rank"] = raw_sorted.index + 1   # 1 = most profitable

# Sanity checks
assert raw_sorted["Rank"].min()    == 1,          "Rank does not start at 1"
assert raw_sorted["Rank"].max()    == len(raw),   "Rank does not end at N"
assert raw_sorted["Rank"].nunique()== len(raw),   "Duplicate ranks detected"
print(f"      Ranks verified      : 1 to {raw_sorted['Rank'].max():,} — all unique")


# ==========================================
# 6. DIAGNOSTICS
# ==========================================

print("\n[6/7] Diagnostics ...")

# Score distribution
print("\n      Profitability score distribution:")
desc = raw_sorted["Profitability"].describe()
for stat, val in desc.items():
    print(f"        {stat:<8}: {val:.4f}")

# Tier breakdown
raw_sorted["Tier"] = pd.cut(
    raw_sorted["Profitability"],
    bins=[0, 0.33, 0.66, 1.0],
    labels=["Low  (0.00–0.33)", "Med  (0.33–0.66)", "High (0.66–1.00)"],
    include_lowest=True
)
print("\n      Tier breakdown:")
for tier, count in raw_sorted["Tier"].value_counts().sort_index().items():
    pct = count / n_total * 100
    print(f"        {tier} : {count:>10,}  ({pct:.1f}%)")

# Component contribution
print("\n      Mean component values (raw $):")
for col in REVENUE_COLS:
    print(f"        + {col:<22}: {raw_sorted[col].mean():>12,.2f}")
for col in COST_COLS:
    print(f"        - {col:<22}: {raw_sorted[col].mean():>12,.2f}")

# Spearman correlations — tells you which features are actually driving rank
print("\n      Spearman ρ with final profitability score:")
for col in REVENUE_COLS + COST_COLS:
    direction = 1 if col in REVENUE_COLS else -1
    rho, _ = spearmanr(raw_sorted[col] * direction, raw_sorted["Profitability"])
    bar = "█" * int(abs(rho) * 20)
    print(f"        {col:<22}  ρ = {rho:+.3f}  {bar}")

# Top 10 preview
id_col = "id" if "id" in raw_sorted.columns else raw_sorted.columns[0]
preview_cols = [id_col, "Rank", "Profitability", "Raw_Score"] + REVENUE_COLS + COST_COLS
print(f"\n      Top 10 most profitable members:")
print(raw_sorted[preview_cols].head(10).to_string(index=False))


# ==========================================
# 7. BUILD & EXPORT SUBMISSION
# ==========================================

print(f"\n[7/7] Building submission ...")

submission = pd.read_excel(TEMPLATE_FILE, sheet_name="Predictions")
print(f"      Template rows : {len(submission):,}")

# Map ID → Rank
rank_map = raw_sorted.set_index(id_col)["Rank"]
submission["Prediction"] = submission["ID"].map(rank_map)

# Check for unmapped IDs
unmapped = submission["Prediction"].isnull().sum()
if unmapped > 0:
    print(f"      WARNING: {unmapped:,} IDs in template not found in dataset — will be null.")

# Final checks
assert submission["Prediction"].between(1, n_total).all(), \
    "Some ranks are outside [1, N] — check ID mapping."
assert submission["Prediction"].nunique() == len(submission), \
    "Duplicate ranks in submission — check for ID collisions."

submission["Prediction"] = submission["Prediction"].astype(int)

print(f"\n      Submission preview:")
print(submission.head(10).to_string(index=False))
print(f"\n      Prediction range : [{submission['Prediction'].min()}, {submission['Prediction'].max()}]")
print(f"      Unique ranks     : {submission['Prediction'].nunique():,}")
print(f"      Null predictions : {submission['Prediction'].isnull().sum()}")

submission.to_excel(OUTPUT_FILE, index=False)

print(f"\n{'='*55}")
print(f"  OUTPUT : {OUTPUT_FILE}")
print(f"  ROWS   : {len(submission):,}")
print(f"  RANKS  : 1 (most profitable) → {submission['Prediction'].max():,} (least)")
print(f"{'='*55}")
print("  Completed successfully.")
print("=" * 55)