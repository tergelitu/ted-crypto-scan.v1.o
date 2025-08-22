# 🪙 TED Crypto Scan

## Project Overview
**Ted Crypto Scan v1.o** is a machine learning and data app for analyzing cryptocurrency data and predicting future events.  
This version includes a Streamlit web app for interactive predictions and visualization.
Each sample is built by:
- Extracting features from a **90-day lookback window** per coin.
- Defining a target “event” over the **next 90 days** (e.g., return thresholds).

---

## Main Components

### 1. `app.py`
- Main application script.  
- Loads the trained **CatBoost model** (`model/catboost_tuned_model.cbm`).  
- Processes input features and generates predictions for crypto events.  
- Powers the **Streamlit app** for interactive predictions and visualization.

### 2. `crypto-scan-demo.ipynb`
- Jupyter Notebook for **data exploration, feature engineering, and model evaluation**.  
- Demonstrates:
  - Feature extraction from raw data (`data/crypto_raw_expanded.csv`).  
  - Target event calculation (next 90 days).  
  - Model training & validation with multiple ML algorithms.  
  - ROC/PR curves, feature importance, and comparison across models.  
- Useful for experimentation, visualization, and benchmarking.

### 3. Model
- `model/catboost_tuned_model.cbm` → tuned CatBoost model ready for inference.  

---

## 🚀 How to Run
1. Install dependencies.  
2. Run the notebook `crypto-scan-demo.ipynb` for interactive analysis and evaluation.  
3. Run `app.py` or launch the Streamlit app for interactive predictions:
  ```powershell
  streamlit run app.py
  ```

---

## 🔮 Possible Upgrades

- Add **coin-level cross-validation** (GroupKFold) to avoid coin overlap between train/test.
- Evaluate with **precision@K, PR-AUC, and profit simulation**, not just ROC.
- Expand dataset with more coins, longer history, and multiple sliding windows.
- Handle **concept drift** by testing across bull vs bear regimes.
- Package feature extraction + model training into a reproducible **pipeline**.
---

## Results & Outcomes

Example results and app screenshots:

![Main Outcome](outcome/main.png)
![Prediction Results](outcome/result.png)


