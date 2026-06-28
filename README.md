# 🔋 BatteryMat-ML
### Battery Voltage Prediction using Machine Learning on Real Materials Project Data

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Materials Project](https://img.shields.io/badge/Data-Materials%20Project-purple.svg)](https://materialsproject.org)

---

## 📌 Project Overview

**BatteryMat-ML** is a Materials Informatics project that applies machine learning to predict the **average voltage** of Li-ion battery materials using real data from the [Materials Project](https://materialsproject.org).

Instead of expensive lab experiments, this pipeline predicts electrochemical properties from chemical descriptors — accelerating battery materials discovery.

---

## 🎯 Problem Statement

> **Can we predict battery voltage from basic chemical features of a material?**

- **Dataset:** 6,847 battery entries from Materials Project (filtered to 2,774 Li-ion)
- **Target:** Average Voltage (V)
- **Approach:** Feature Engineering → EDA → ML Modeling → Analysis

---

## 📊 Key Results

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Linear Regression (Baseline) | 0.41 | 0.89 V | 1.12 V |
| Random Forest (Tuned) | 0.70 | 0.57 V | 0.80 V |
| **Weighted RF (Final)** | **0.71** | **0.58 V** | **0.77 V** |

**Key Finding:** Thermodynamic stability (Stability Charge & Discharge) is the dominant predictor of battery voltage, consistent with electrochemical theory (Gibbs free energy → cell potential).

---

## 🧪 Scientific Concepts

| Concept | Applied In |
|---------|-----------|
| Structure-Property Relationship | Feature Engineering from formula |
| Thermodynamic Stability | Top feature in importance analysis |
| Pauling Electronegativity | Descriptor for redox potential |
| Data Imbalance | Weighted training for high-voltage materials |
| Bias-Variance Tradeoff | Tuned RF with max_depth & min_samples_leaf |
| Cross-Validation | 5-fold CV for robust evaluation |

---

## 🗂️ Project Structure

```
BatteryMat-ML/
│
├── data.csv                  # Raw data from Materials Project
├── src/
│   └── pipeline.py           # Full ML pipeline (run this)
├── notebooks/
│   └── BatteryMat_ML.ipynb   # Step-by-step notebook
├── outputs/
│   ├── actual_vs_predicted.png
│   ├── residual_plot.png
│   ├── error_distribution.png
│   ├── feature_importance.png
│   ├── mae_by_voltage_range.png
│   ├── model_comparison.png
│   ├── predictions.csv
│   └── feature_importance.csv
└── README.md
```

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 2. Run the pipeline
```bash
python src/pipeline.py
```

### 3. Or open the notebook
```bash
jupyter notebook notebooks/BatteryMat_ML.ipynb
```

---

## 🔬 Methodology

### Step 1 — Data Collection
- Source: Materials Project Battery Explorer (6,847 entries)
- Filter: Li-ion only → 2,774 materials

### Step 2 — Feature Engineering
Extracted 9 chemical descriptors from battery formula:
- `mean_electronegativity` — Pauling scale average
- `mean_atomic_weight` — average atomic mass
- `mean_atomic_radius` — average atomic radius
- `mean_atomic_number` — average atomic number
- `n_elements` — number of unique elements
- `Stability Charge/Discharge` — thermodynamic stability (meV/atom)
- `Max Delta Volume` — volume change during cycling
- `avg_atomic_weight` — weighted average atomic weight

### Step 3 — Data Cleaning
- Removed voltages < 0 V (unphysical DFT results)
- Removed voltages > 8 V (extreme theoretical outliers)
- Final dataset: **2,692 samples**

### Step 4 — Modeling
1. **Linear Regression** as baseline
2. **Random Forest** tuned with `max_depth=12`, `min_samples_leaf=5`
3. **Weighted Random Forest** — higher weights for high-voltage materials (>5V) to address class imbalance

### Step 5 — Analysis
- Overfitting check (Train vs Test R²)
- Feature importance analysis
- Error analysis by voltage range
- Residual plot

---

## 📈 Plots

### Actual vs Predicted
![Actual vs Predicted](outputs/actual_vs_predicted.png)

### Feature Importance
![Feature Importance](outputs/feature_importance.png)

### MAE by Voltage Range
The model performs well in the 2–6V range. Prediction error increases in 6–8V due to only **32 samples** available in that range.

![MAE by Range](outputs/mae_by_voltage_range.png)

---

## 💡 Key Insights

1. **Stability features dominate** — `Stability Discharge` and `Stability Charge` together account for >40% of feature importance, aligning with electrochemical theory
2. **Data imbalance matters** — only 32 samples in the 6–8V range cause higher prediction errors there
3. **Non-linear relationships** — Random Forest significantly outperforms Linear Regression (R²: 0.71 vs 0.41), showing voltage-structure relationships are non-linear
4. **Electronegativity is the 3rd most important feature**, consistent with its role in determining redox potential

---

## 🔭 Future Work

- [ ] Add more features: crystal system, space group, lattice parameters
- [ ] Extend to multi-target prediction (capacity + energy + voltage)
- [ ] Apply GNN (Graph Neural Network) on crystal structure graphs
- [ ] Test XGBoost and ensemble methods
- [ ] Collect more high-voltage material data to address imbalance

---

## 👤 Author

**Mohamad Javad Yarahmadi**  
Materials Informatics Student — Term 2  
Shiraz, Iran

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/YOUR_HANDLE)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/YOUR_HANDLE)

---

## 📄 Data Source

Materials Project Battery Explorer  
Wang, A., Kingsbury, R., McDermott, M. et al. *A framework for quantifying uncertainty in DFT energy corrections.* Scientific Reports (2021).

---

## 📝 License

MIT License — feel free to use and build on this project.
