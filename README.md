# Bank Customer Churn Prediction & Risk Scoring

This repository contains an end‑to‑end machine learning project for **bank customer churn prediction** with **risk scoring** and **explainable AI**. It includes:

- A full modeling pipeline in `work.py` (EDA → preprocessing → feature engineering → model training → evaluation → SHAP explainability).
- An interactive **Streamlit** web app in `streamlit_app.py` for real‑time churn risk scoring, feature importance visualization, and what‑if simulations.
- Pre‑trained models stored in the `models/` directory.
- The banking dataset (`European...Bank.csv`) used for training and testing.

---

## 🔍 Project Overview

Customer churn is a critical challenge for retail banks because it directly impacts:

- Customer Lifetime Value (CLV)
- Revenue stability
- Cross‑sell and upsell opportunities
- Long‑term competitiveness

This project builds a **churn intelligence system** that:

- Predicts whether a customer is likely to churn.
- Outputs an individual **churn probability score (0–1)**.
- Identifies key churn drivers using **SHAP** for explainability.
- Exposes the model through a **Streamlit dashboard** for business users.

---

## 📂 Repository Structure

```text
.
├── European...Bank.csv      # Bank customer dataset
├── models/                  # Saved models (e.g., XGBoost.pkl, scaler.pkl, etc.)
├── streamlit_app.py         # Streamlit web application
└── work.py                  # Main modeling script (data → models → SHAP)
```

### `work.py`

Contains the full offline data science workflow:

- Load and inspect the dataset.
- Preprocessing:
  - Drop non‑informative columns (e.g., `CustomerId`, `Surname`, `RowNumber`).
  - Encode categorical variables (`Geography`, `Gender`) with one‑hot encoding.
  - Scale numerical features for Logistic Regression.
  - Handle class imbalance using **SMOTE**.
- Feature engineering:
  - Balance‑to‑salary ratio.
  - Products‑per‑tenure.
  - Engagement–product interaction.
  - Age‑tenure ratio.
  - Zero‑balance flag.
- Model training:
  - Logistic Regression (baseline)
  - Decision Tree
  - Random Forest
  - Gradient Boosting
  - XGBoost
- Evaluation:
  - Accuracy, Precision, Recall, F1‑Score, ROC‑AUC.
- Explainability:
  - **SHAP** global feature importance and local explanations.
- Model persistence:
  - Save trained models (and scaler, if used) into `models/` using `joblib`.

### `streamlit_app.py`

Implements the interactive app with (typically) four main modules:

1. **Customer Churn Risk Calculator**  
   - Input customer attributes (age, balance, products, geography, etc.).  
   - Compute and display churn probability and risk tier.

2. **Probability Distribution View**  
   - Show the distribution of churn probabilities across customers.  
   - Visualize overall portfolio risk.

3. **Feature Importance Dashboard**  
   - Display SHAP‑based global feature importance.  
   - Help business users understand key churn drivers.

4. **What‑If Scenario Simulator**  
   - Adjust features (e.g., making a customer active, adding a product).  
   - See how churn probability changes in real time.

---

## 🧰 Requirements

Install dependencies (preferably inside a virtual environment):

```bash
pip install -r requirements.txt
```

If you don’t have a `requirements.txt` yet, the main packages are:

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn shap streamlit plotly joblib
```

---

## 📊 Data

Place the dataset file in the project root as:

```text
European...Bank.csv
```

The dataset typically includes:

- `CreditScore`
- `Geography` (France, Spain, Germany)
- `Gender` (Male, Female)
- `Age`
- `Tenure`
- `Balance`
- `NumOfProducts`
- `HasCrCard`
- `IsActiveMember`
- `EstimatedSalary`
- `Exited` (target: 1 = churned, 0 = retained)

Update the filename/path in `work.py` and `streamlit_app.py` if your CSV has a different name or location.

---

## 🚀 How to Run the Project

### 1. Train Models & Generate SHAP Explanations

From the project root:

```bash
python work.py
```

This will:

- Load the dataset.
- Train all configured models.
- Evaluate performance.
- Compute SHAP values for the final model (e.g., XGBoost).
- Save the trained model(s) and scaler into the `models/` folder.

Make sure the `models/` directory exists or is created inside `work.py` (e.g., using `os.makedirs("models", exist_ok=True)`).

### 2. Launch the Streamlit App

Once the models are saved in `models/`:

```bash
streamlit run streamlit_app.py
```

Then open the URL shown in the terminal (typically `http://localhost:8501`) in your browser.

---

## 🧠 Explainable AI (SHAP)

The project uses **SHAP (SHapley Additive exPlanations)** to:

- Rank features globally by their contribution to churn.
- Explain individual predictions for specific customers.
- Support regulatory and business interpretability requirements.

Key artifacts:

- SHAP summary plots (global importance).
- SHAP dependence plots for key features (e.g., Age, Balance, Activity).
- Optional force plots for local explanations.

---

## 📈 Results (To Be Filled)

You can update this section with your final metrics from `work.py`, for example:

```text
Best model: XGBoost

Accuracy:      0.841
Precision:     0.630813953488
Recall:        0.533169533169
F1-Score:      0.577896138482
ROC-AUC:       0.833789104975
```

Optionally, include screenshots of:

- The Streamlit dashboard.
- SHAP feature importance plots.
- ROC curves.

---

## 🏗️ Future Work

- Add time‑series or transaction‑level behavioral features.
- Try additional ensemble or deep learning models.
- Integrate with a real‑time banking system via an API.
- Extend the Streamlit app with authentication and role‑based views.

---

## 📄 License

Specify your license here, for example:

```text
MIT License
```

or link to `LICENSE` if you add one.

---

## 🙌 Acknowledgments

- Unified Mentor for project guidance.
- European banking dataset used for experimentation.
- Open‑source libraries: scikit‑learn, XGBoost, SHAP, Streamlit.
