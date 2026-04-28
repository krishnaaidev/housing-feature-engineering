# 🏠 Housing Feature Engineering

A modular, reproducible pipeline that transforms the California Housing dataset into a **model‑ready** form.

## 🔧 Features
- **Missing value imputation** (median for `total_bedrooms`)
- **Domain‑specific ratios** (`rooms_per_household`, etc.)
- **Pairwise interaction terms** (all 11 numeric features)
- **One‑hot encoding** for `ocean_proximity`
- **Standard scaling** (zero mean, unit variance)
- Target variable `median_house_value` preserved unscaled

## 📦 Repository Structure
.
├── data/ # Engineered dataset
│ └── engineered_housing.csv
├── notebooks/
│ └── run_in_colab.ipynb # Run directly in Google Colab
├── src/ # Core transformation class
│ ├── config.py
│ └── feature_engineering.py
├── main.py # Run locally
├── requirements.txt
└── README.md


## 🚀 Quick Start

### Option 1: Google Colab (no installation)
1. Open [`notebooks/run_in_colab.ipynb`](notebooks/Housing_Dataset.ipynb) in [Colab](https://colab.research.google.com/).
2. Run all cells – the notebook downloads the raw data, engineers the features, and **automatically downloads the final CSV** to your computer.

### Option 2: Local (VSCode)
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py