"""
============================================================
  BatteryMat-ML | Battery Voltage Prediction Pipeline
  Author : Mohamad Javad Yarahmadi
  Field  : Materials Informatics — Term 2
  Data   : Materials Project (materialsproject.org)
============================================================

WHAT THIS SCRIPT DOES:
  1. Load real battery data from Materials Project
  2. Filter to Li-ion materials only
  3. Engineer chemical descriptors from formula strings
  4. Clean data (remove unphysical voltage outliers)
  5. Train Linear Regression (baseline) + Weighted Random Forest
  6. Evaluate with R2, MAE, RMSE, and 5-Fold Cross-Validation
  7. Generate 6 publication-quality plots
  8. Save all outputs to /outputs/

HOW TO RUN:
  pip install pandas numpy scikit-learn matplotlib seaborn
  python pipeline.py
"""

# ============================================================
# SECTION 0 — IMPORTS
# ============================================================
# numpy      : fast numerical computing (arrays, math)
# pandas     : data tables — read CSV, filter, group, merge
# matplotlib : low-level plotting engine (figure, axes, save)
# seaborn    : high-level statistical plots built on matplotlib
# sklearn    : machine learning — models, splits, metrics
# warnings   : suppress non-critical Python warnings
# os         : operating system tasks (create folders)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")   # hide non-critical warnings
os.makedirs("outputs", exist_ok=True)  # create output folder if missing

print("=" * 60)
print("  BatteryMat-ML | Voltage Prediction Pipeline")
print("=" * 60)


# ============================================================
# SECTION 1 — LOAD DATA
# ============================================================
# pd.read_csv() reads a CSV file into a pandas DataFrame.
# A DataFrame is like a smart spreadsheet in Python:
#   - Rows    = individual battery materials
#   - Columns = properties (formula, voltage, capacity, ...)
#
# df.shape returns (number_of_rows, number_of_columns)
# ============================================================

df = pd.read_csv("data.csv")
print(f"\n[1] Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")


# ============================================================
# SECTION 2 — FILTER: Li-ion materials only
# ============================================================
# The dataset contains many working ions: Li, Mg, Na, Ca, K...
# We focus on Lithium (Li) — most important commercial chemistry.
#
# Boolean indexing in pandas:
#   df["column"] == "value"  →  True/False for each row
#   df[condition]            →  keeps only rows where True
#
# .copy() creates an independent copy to avoid pandas warnings
# about modifying a slice of the original DataFrame.
# ============================================================

df_li = df[df["Working Ion"] == "Li"].copy()
print(f"[2] Li-ion materials: {len(df_li)} samples")


# ============================================================
# SECTION 3 — FEATURE ENGINEERING
# ============================================================
# The raw data only contains chemical formulas like "LiFePO4".
# Machine learning models need NUMBERS, not text strings.
#
# We extract 9 numerical descriptors from each formula:
#   mean_electronegativity  — how strongly atoms attract electrons
#   mean_atomic_weight      — average atomic mass (g/mol)
#   mean_atomic_radius      — average atom size (pm)
#   mean_atomic_number      — average proton count (Z)
#   avg_atomic_weight       — weighted average atomic mass
#   n_elements              — count of unique elements
#   + 3 columns already in the dataset (Stability, Max Delta Volume)
#
# Converting raw chemical data into useful ML features is called
# "Feature Engineering" — one of the most important ML skills.
# ============================================================

def parse_elements(formula):
    """
    Extract element symbols from a chemical formula string.

    Uses regular expression (regex) pattern [A-Z][a-z]?
    which matches: one uppercase letter optionally followed
    by one lowercase letter.

    Examples:
        "LiFePO4"  → ["Li", "Fe", "P", "O"]
        "NiMnO2"   → ["Ni", "Mn", "O"]
        "LiCoO2"   → ["Li", "Co", "O"]
    """
    import re
    return re.findall(r"[A-Z][a-z]?", formula)


# ----------------------------------------------------------
# Lookup dictionaries: element symbol → property value
# These are standard values from chemistry reference tables.
# ----------------------------------------------------------

# Pauling electronegativity scale
# Higher = atom pulls electrons more strongly toward itself
# Directly relates to redox potential → determines voltage
electronegativity = {
    "H":2.20,"Li":0.98,"Be":1.57,"B":2.04,"C":2.55,"N":3.04,"O":3.44,
    "F":3.98,"Na":0.93,"Mg":1.31,"Al":1.61,"Si":1.90,"P":2.19,"S":2.58,
    "Cl":3.16,"K":0.82,"Ca":1.00,"Sc":1.36,"Ti":1.54,"V":1.63,"Cr":1.66,
    "Mn":1.55,"Fe":1.83,"Co":1.88,"Ni":1.91,"Cu":1.90,"Zn":1.65,"Ga":1.81,
    "Ge":2.01,"As":2.18,"Se":2.55,"Br":2.96,"Rb":0.82,"Sr":0.95,"Y":1.22,
    "Zr":1.33,"Nb":1.60,"Mo":2.16,"Tc":1.90,"Ru":2.20,"Rh":2.28,"Pd":2.20,
    "Ag":1.93,"Cd":1.69,"In":1.78,"Sn":1.96,"Sb":2.05,"Te":2.10,"I":2.66,
    "Cs":0.79,"Ba":0.89,"La":1.10,"Ce":1.12,"Hf":1.30,"Ta":1.50,"W":2.36,
    "Re":1.90,"Os":2.20,"Ir":2.20,"Pt":2.28,"Au":2.54,"Hg":2.00,"Tl":1.62,
    "Pb":2.33,"Bi":2.02,"Po":2.00,"At":2.20,"Fr":0.70,"Ra":0.89,
    "Ac":1.10,"Th":1.30,"Pa":1.50,"U":1.38,"Np":1.36,"Pu":1.28
}

# Standard atomic weights (g/mol)
# Correlates with crystal structure type and density
atomic_weight = {
    "H":1.008,"Li":6.941,"Be":9.012,"B":10.81,"C":12.01,"N":14.01,"O":16.00,
    "F":19.00,"Na":22.99,"Mg":24.31,"Al":26.98,"Si":28.09,"P":30.97,"S":32.07,
    "Cl":35.45,"K":39.10,"Ca":40.08,"Sc":44.96,"Ti":47.87,"V":50.94,"Cr":52.00,
    "Mn":54.94,"Fe":55.85,"Co":58.93,"Ni":58.69,"Cu":63.55,"Zn":65.38,"Ga":69.72,
    "Ge":72.64,"As":74.92,"Se":78.96,"Br":79.90,"Rb":85.47,"Sr":87.62,"Y":88.91,
    "Zr":91.22,"Nb":92.91,"Mo":95.96,"Tc":98.00,"Ru":101.1,"Rh":102.9,"Pd":106.4,
    "Ag":107.9,"Cd":112.4,"In":114.8,"Sn":118.7,"Sb":121.8,"Te":127.6,"I":126.9,
    "Cs":132.9,"Ba":137.3,"La":138.9,"Ce":140.1,"Hf":178.5,"Ta":180.9,"W":183.8,
    "Re":186.2,"Os":190.2,"Ir":192.2,"Pt":195.1,"Au":197.0,"Hg":200.6,"Tl":204.4,
    "Pb":207.2,"Bi":209.0
}

# Atomic radii in picometers (pm)
# Affects lattice parameters and Li+ ion diffusion pathways
atomic_radius = {
    "H":53,"Li":167,"Be":112,"B":87,"C":67,"N":56,"O":48,"F":42,"Na":190,
    "Mg":145,"Al":118,"Si":111,"P":98,"S":88,"Cl":79,"K":243,"Ca":194,
    "Sc":184,"Ti":176,"V":171,"Cr":166,"Mn":161,"Fe":156,"Co":152,"Ni":149,
    "Cu":145,"Zn":142,"Ga":136,"Ge":125,"As":114,"Se":103,"Br":94,"Rb":265,
    "Sr":219,"Y":212,"Zr":206,"Nb":198,"Mo":190,"Tc":183,"Ru":178,"Rh":173,
    "Pd":169,"Ag":165,"Cd":161,"In":156,"Sn":145,"Sb":133,"Te":123,"I":115,
    "Cs":298,"Ba":253,"La":195,"Ce":185,"Hf":208,"Ta":200,"W":193,"Re":188,
    "Os":185,"Ir":180,"Pt":177,"Au":174,"Hg":171,"Tl":156,"Pb":154,"Bi":143
}

# Atomic numbers (number of protons = Z)
# Proxy for electron configuration and chemical bonding type
atomic_number = {
    "H":1,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Na":11,"Mg":12,
    "Al":13,"Si":14,"P":15,"S":16,"Cl":17,"K":19,"Ca":20,"Sc":21,"Ti":22,
    "V":23,"Cr":24,"Mn":25,"Fe":26,"Co":27,"Ni":28,"Cu":29,"Zn":30,"Ga":31,
    "Ge":32,"As":33,"Se":34,"Br":35,"Rb":37,"Sr":38,"Y":39,"Zr":40,"Nb":41,
    "Mo":42,"Tc":43,"Ru":44,"Rh":45,"Pd":46,"Ag":47,"Cd":48,"In":49,"Sn":50,
    "Sb":51,"Te":52,"I":53,"Cs":55,"Ba":56,"La":57,"Ce":58,"Hf":72,"Ta":73,
    "W":74,"Re":75,"Os":76,"Ir":77,"Pt":78,"Au":79,"Hg":80,"Tl":81,"Pb":82,"Bi":83
}


def mean_prop(formula, prop_dict):
    """
    Compute the arithmetic mean of a property across all
    elements found in a chemical formula string.

    Steps:
      1. Parse formula → get list of element symbols
      2. Look up each element's value in prop_dict
      3. Return np.mean of valid values (skip missing)
      4. Return np.nan if no elements found in dict

    Example — LiFePO4 with electronegativity:
      elements : ["Li", "Fe", "P", "O"]
      values   : [0.98, 1.83, 2.19, 3.44]
      mean     : (0.98 + 1.83 + 2.19 + 3.44) / 4 = 2.11
    """
    elems = parse_elements(formula)
    vals  = [prop_dict[e] for e in elems if e in prop_dict]
    return np.mean(vals) if vals else np.nan
    # np.nan = "Not a Number" — Python's missing value marker


def avg_atomic_weight(formula):
    """
    Compute mean atomic weight, using .get() for safe lookup.
    .get(key, default) returns default if key not in dict.
    np.nanmean() computes mean while ignoring NaN values.
    """
    elems = parse_elements(formula)
    vals  = [atomic_weight.get(e, np.nan) for e in elems]
    return np.nanmean(vals) if vals else np.nan


# .apply(lambda x: ...) runs a function on every row
# lambda is an anonymous (one-line) function: lambda input: output
df_li["mean_electronegativity"] = df_li["Battery Formula"].apply(
    lambda x: mean_prop(x, electronegativity))

df_li["mean_atomic_weight"]     = df_li["Battery Formula"].apply(
    lambda x: mean_prop(x, atomic_weight))

df_li["mean_atomic_radius"]     = df_li["Battery Formula"].apply(
    lambda x: mean_prop(x, atomic_radius))

df_li["mean_atomic_number"]     = df_li["Battery Formula"].apply(
    lambda x: mean_prop(x, atomic_number))

df_li["avg_atomic_weight"]      = df_li["Battery Formula"].apply(avg_atomic_weight)

df_li["n_elements"]             = df_li["Battery Formula"].apply(
    lambda x: len(set(parse_elements(x))))
# set() removes duplicates: ["Li","Fe","O","O"] → {"Li","Fe","O"}
# len() counts unique elements

print(f"[3] Features engineered: {df_li.shape[1]} total columns")


# ============================================================
# SECTION 4 — DEFINE TARGET AND FEATURES, CLEAN DATA
# ============================================================
# In supervised ML:
#   X = input features (what the model uses to predict)
#   y = target variable (what we want to predict)
#
# Cleaning: we remove physically unrealistic voltage values:
#   voltage < 0 V → DFT calculation artifact (not real)
#   voltage > 8 V → extreme theoretical material (not practical)
#
# .dropna() removes any row containing at least one NaN value.
# This is necessary because ML models cannot handle NaN inputs.
# ============================================================

target_col   = "Average Voltage (V)"  # y: what we predict

feature_cols = [
    "mean_electronegativity",         # redox potential proxy
    "Stability Charge (meV/atom)",    # thermodynamic stability, charged state
    "n_elements",                     # formula complexity
    "avg_atomic_weight",              # structural weight proxy
    "mean_atomic_radius",             # lattice / diffusion proxy
    "mean_atomic_weight",             # mass-based descriptor
    "mean_atomic_number",             # electron configuration proxy
    "Stability Discharge (meV/atom)", # thermodynamic stability, discharged state
    "Max Delta Volume",               # mechanical stability during cycling
]

df_model = df_li[feature_cols + [target_col]].dropna()

# Remove physically unrealistic voltage values
df_clean = df_model[
    (df_model[target_col] > 0) &  # must be positive
    (df_model[target_col] < 8)    # < 8V is practical battery range
].copy()

print(f"[4] After cleaning: {len(df_clean)} samples")
print(f"    Removed {len(df_model) - len(df_clean)} outliers (V < 0 or V > 8)")


# ============================================================
# SECTION 5 — TRAIN / TEST SPLIT
# ============================================================
# We divide the data into two non-overlapping sets:
#
#   Training set (80%): model LEARNS from these samples
#   Test set (20%)    : model is EVALUATED on unseen samples
#
# This is essential — if we evaluate on training data, the
# model might just memorize answers (overfitting) and appear
# perfect while failing on new data.
#
# random_state=42: fixes the random split → same result
# every time you run the code (reproducibility).
# ============================================================

X = df_clean[feature_cols]  # feature matrix — shape: (n_samples, 9)
y = df_clean[target_col]    # target vector  — shape: (n_samples,)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,    # 20% → test, 80% → train
    random_state=42
)
print(f"[5] Train: {len(X_train)} samples | Test: {len(X_test)} samples")


# ============================================================
# SECTION 6 — MODEL TRAINING
# ============================================================
# We train and compare two models:
#
# MODEL 1 — Linear Regression (Baseline)
#   Assumes: Voltage = w1*X1 + w2*X2 + ... + bias
#   Fits a straight-line (hyperplane) through the data.
#   Simple and interpretable, but limited to linear patterns.
#   Purpose: establish a minimum performance benchmark.
#
# MODEL 2 — Weighted Random Forest (Final)
#   Builds an ensemble of 500 decision trees.
#   Each tree splits data on feature thresholds to reduce error.
#   Final prediction = average of all 500 trees.
#   Can capture complex non-linear structure-property relationships.
#   Weighted: assigns higher importance to rare high-voltage samples.
# ============================================================

print("\n[6] Training models...")

# ----------------------------------------------------------
# Model 1: Linear Regression (Baseline)
# ----------------------------------------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)       # .fit() = learn weights from training data
y_pred_lr = lr.predict(X_test) # .predict() = apply learned weights to test data


# ----------------------------------------------------------
# Model 2: Weighted Random Forest (Final Model)
# ----------------------------------------------------------

# Step A: Build sample weight array
# All samples start with equal weight = 1.0
sample_weights = np.ones(len(y_train))

# Increase weight for high-voltage materials because:
# - Only 32 samples exist in the 6–8V range (severe imbalance)
# - Without extra weight, model ignores these rare materials
# - Weight 2× for V > 5V, weight 3× for V > 6V
sample_weights[y_train > 5] = 2.0
sample_weights[y_train > 6] = 3.0

# Step B: Configure the Random Forest
rf = RandomForestRegressor(
    n_estimators=500,      # build 500 trees → stable, averaged predictions
    max_depth=12,          # limit tree depth → prevents memorizing train data
    min_samples_leaf=5,    # each leaf needs ≥5 samples → generalizes better
    max_features="sqrt",   # each tree sees √9 ≈ 3 features → tree diversity
    random_state=42,       # reproducibility
    n_jobs=-1              # use all CPU cores in parallel → faster training
)

# Step C: Train with sample weights
rf.fit(X_train, y_train, sample_weight=sample_weights)
y_pred_rf = rf.predict(X_test)

# Step D: 5-Fold Cross-Validation
# Splits data into 5 parts, trains/tests 5 times, reports average.
# More reliable than a single train/test split.
cv_scores = cross_val_score(rf, X, y, cv=5, scoring="r2")
print(f"    CV R2: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")


# ============================================================
# SECTION 7 — EVALUATION METRICS
# ============================================================
# Three standard regression metrics:
#
# R² (R-squared, coefficient of determination):
#   Fraction of variance in y explained by the model.
#   R² = 1.0 → perfect predictions
#   R² = 0.0 → model just predicts the mean every time
#   R² < 0   → model is worse than predicting the mean
#
# MAE (Mean Absolute Error):
#   Average of |actual - predicted| across all test samples.
#   Intuitive: "on average, we are off by X volts."
#   MAE = 0.58V → predictions are off by ~0.58V on average.
#
# RMSE (Root Mean Squared Error):
#   Square root of the average squared errors.
#   Penalizes large errors more heavily than MAE.
#   Always ≥ MAE; large gap between them = outlier predictions exist.
# ============================================================

def metrics(y_true, y_pred, name):
    """Compute and print R², MAE, RMSE for a given model."""
    r2   = r2_score(y_true, y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n  {name}")
    print(f"  {'R2':8s}: {r2:.4f}")
    print(f"  {'MAE':8s}: {mae:.4f} V")
    print(f"  {'RMSE':8s}: {rmse:.4f} V")
    return r2, mae, rmse

print("\n[7] Model Performance:")
lr_r2, lr_mae, lr_rmse = metrics(y_test, y_pred_lr, "Linear Regression (Baseline)")
rf_r2, rf_mae, rf_rmse = metrics(y_test, y_pred_rf, "Weighted Random Forest (Final)")


# ============================================================
# SECTION 8 — VISUALIZATION (6 PLOTS)
# ============================================================
# Plot 1: Actual vs Predicted   — core performance visual
# Plot 2: Residual Plot         — checks for systematic errors
# Plot 3: Error Distribution    — checks if errors are random
# Plot 4: Feature Importance    — which descriptors matter most?
# Plot 5: MAE by Voltage Range  — where does the model struggle?
# Plot 6: Model Comparison      — LR vs Weighted RF side by side
#
# All saved at dpi=300 (high resolution) for reports/papers.
# ============================================================

print("\n[8] Generating plots...")
sns.set_theme(style="whitegrid", context="talk")
# style="whitegrid" → white background with grid lines
# context="talk"    → larger fonts suitable for presentations


# ----------------------------------------------------------
# Plot 1: Actual vs Predicted
# ----------------------------------------------------------
# Each dot = one test material
# X-axis = true voltage, Y-axis = predicted voltage
# Red dashed line = perfect prediction (actual = predicted)
# Dots above line = model underestimated the voltage
# Dots below line = model overestimated the voltage
# ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 7))
sns.scatterplot(
    x=y_test, y=y_pred_rf,
    alpha=0.6,       # transparency: 0=invisible, 1=opaque
    s=65,            # marker size in points²
    color="#1f77b4",
    edgecolor="white",
    linewidth=0.6,
    ax=ax
)
ax.plot([0, 8], [0, 8],
        color="#d62728", linestyle="--",
        linewidth=2.5, label="Perfect Prediction")
ax.set(xlim=(0, 8), ylim=(0, 8),
       title="Actual vs Predicted Battery Voltage",
       xlabel="Actual Average Voltage (V)",
       ylabel="Predicted Average Voltage (V)")
ax.text(0.4, 7.1,
        f"$R^2$ = {rf_r2:.3f}\nMAE = {rf_mae:.3f} V\nRMSE = {rf_rmse:.3f} V",
        fontsize=11,
        bbox=dict(facecolor="white", edgecolor="gray",
                  boxstyle="round,pad=0.4", alpha=0.95))
ax.legend()
plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png", dpi=300, bbox_inches="tight")
plt.close()  # close figure to free memory


# ----------------------------------------------------------
# Plot 2: Residual Plot
# ----------------------------------------------------------
# Residual = Actual - Predicted
# Good model: residuals scattered randomly around 0
# Bad model: residuals show a curve/pattern (systematic error)
# ----------------------------------------------------------
residuals = y_test.values - y_pred_rf

fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(
    x=y_pred_rf, y=residuals,
    alpha=0.6, s=60, color="#2ca02c",
    edgecolor="white", linewidth=0.6, ax=ax
)
ax.axhline(0, color="#d62728", linestyle="--", linewidth=2)
# axhline(y) draws a horizontal reference line at y=0
ax.set(title="Residual Plot (Weighted RF)",
       xlabel="Predicted Average Voltage (V)",
       ylabel="Residual (Actual − Predicted)")
plt.tight_layout()
plt.savefig("outputs/residual_plot.png", dpi=300, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------
# Plot 3: Error Distribution
# ----------------------------------------------------------
# Histogram of all residuals
# kde=True adds a smooth density curve (Kernel Density Estimate)
# Good model: bell-shaped curve centered near 0
# ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
sns.histplot(
    residuals, bins=35, kde=True,
    color="#9467bd", edgecolor="white", ax=ax
)
ax.axvline(0, color="#d62728", linestyle="--", linewidth=2)
# axvline(x) draws a vertical reference line at x=0
ax.set(title="Distribution of Prediction Errors",
       xlabel="Prediction Error (Actual − Predicted) [V]",
       ylabel="Count")
plt.tight_layout()
plt.savefig("outputs/error_distribution.png", dpi=300, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------
# Plot 4: Feature Importance
# ----------------------------------------------------------
# Random Forest tracks how much each feature reduces
# prediction error across all 500 trees.
# Importance values sum to 1.0 across all features.
# Higher bar = feature contributes more to predictions.
# ----------------------------------------------------------
importance_df = pd.DataFrame({
    "Feature"   : feature_cols,
    "Importance": rf.feature_importances_  # built-in RF attribute
}).sort_values("Importance", ascending=False)
# ascending=False → highest importance bar at top of chart

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=importance_df, x="Importance", y="Feature",
            palette="viridis", ax=ax)
ax.set(title="Feature Importance for Battery Voltage Prediction",
       xlabel="Importance Score", ylabel="Feature")
ax.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=300, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------
# Plot 5: MAE by Voltage Range
# ----------------------------------------------------------
# pd.cut() bins a continuous variable into discrete intervals.
# This reveals which voltage range the model struggles with most.
# ----------------------------------------------------------
results_df = pd.DataFrame({
    "Actual"   : y_test.values,
    "Predicted": y_pred_rf
})
results_df["AbsError"] = (results_df["Actual"] - results_df["Predicted"]).abs()
results_df["Range"]    = pd.cut(
    results_df["Actual"],
    bins=[0, 2, 4, 6, 8],
    labels=["0-2 V", "2-4 V", "4-6 V", "6-8 V"]
)
mae_by_range = results_df.groupby("Range")["AbsError"].mean()
# .groupby() splits rows into groups by "Range"
# .mean() computes average AbsError within each group

fig, ax = plt.subplots(figsize=(7, 5))
sns.barplot(x=mae_by_range.index, y=mae_by_range.values,
            palette="Reds_d", ax=ax)
ax.set(title="Mean Absolute Error by Voltage Range",
       xlabel="Voltage Range", ylabel="Mean Absolute Error (V)")
plt.tight_layout()
plt.savefig("outputs/mae_by_voltage_range.png", dpi=300, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------
# Plot 6: Model Comparison (3-panel bar chart)
# ----------------------------------------------------------
# Side-by-side comparison of Linear Regression vs Weighted RF
# on three metrics: R², MAE, RMSE.
# plt.subplots(1, 3) creates 1 row × 3 columns of plots.
# zip() pairs axes with metric names for clean iteration.
# ----------------------------------------------------------
comparison = pd.DataFrame({
    "Model" : ["Linear Regression", "Weighted RF"],
    "R2"    : [lr_r2,  rf_r2],
    "MAE"   : [lr_mae, rf_mae],
    "RMSE"  : [lr_rmse, rf_rmse]
})

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
colors = ["#1f77b4", "#ff7f0e"]  # blue for LR, orange for RF

for ax, col in zip(axes, ["R2", "MAE", "RMSE"]):
    bars = ax.bar(comparison["Model"], comparison[col],
                  color=colors, edgecolor="white", linewidth=1.5)
    ax.set_title(col, fontweight="bold")
    ax.set_ylabel(col)
    ax.set_xticklabels(["LR", "Weighted RF"], fontsize=11)
    for bar, val in zip(bars, comparison[col]):
        # Add numeric value label centered on top of each bar
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", fontsize=10)

plt.suptitle("Model Comparison", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=300, bbox_inches="tight")
plt.close()


# ============================================================
# SECTION 9 — SAVE OUTPUTS
# ============================================================
# Save DataFrames as CSV files for further analysis,
# dashboard integration, or sharing with collaborators.
# index=False → don't write row numbers to the CSV.
# ============================================================

results_df.to_csv("outputs/predictions.csv", index=False)
importance_df.to_csv("outputs/feature_importance.csv", index=False)
comparison.to_csv("outputs/model_comparison.csv", index=False)

print("\n[9] All outputs saved to /outputs/")
print("\n" + "=" * 60)
print("  FINAL RESULTS — Weighted Random Forest")
print("=" * 60)
print(f"  Test R²   : {rf_r2:.4f}")
print(f"  Test MAE  : {rf_mae:.4f} V")
print(f"  Test RMSE : {rf_rmse:.4f} V")
print(f"  CV R²     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print("=" * 60)
print("\n  Plots saved: outputs/*.png")
print("  Pipeline complete ✅")
