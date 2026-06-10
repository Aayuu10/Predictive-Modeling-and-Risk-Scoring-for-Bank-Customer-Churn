import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from xgboost import XGBClassifier
import shap
import joblib

os.makedirs("models", exist_ok=True)

#DATA PREPROCESSING

df = pd.read_csv("European_Bank.csv")
#print(df.head())

#Dropping non-informative features
df.drop(['CustomerId', 'Surname'], axis=1, inplace=True)

#One-hot encode categorical value
df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)

#No missing values in the dataset
print(df.isnull().sum())

#FEATURE ENGINEERING

#Balance_Salary_Ratio
df['Balance_Salary_Ratio'] = df['Balance'] / (df['EstimatedSalary'] + 1)

#Product density indicator
df['Products_Per_Tenure'] = df['NumOfProducts'] / (df['Tenure'] + 1)

#Engagement-product interaction
df['Engagement_Product'] = df['IsActiveMember'] * df['NumOfProducts']

#Age-tenure interaction features
df['Age_Tenure_Ratio'] = df['Age'] / (df['Tenure'] + 1)


#Train Test split
X = df.drop('Exited', axis=1)
y = df['Exited']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state= 42,stratify= y)

sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)


#TRAINING MODEL
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000, solver='saga', n_jobs=-1), 
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(random_state=42),
    "XGBoost":             XGBClassifier(eval_metric='logloss', random_state=42)          
}

results = {}
for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    joblib.dump(model, f"models/{name.replace(' ', '_')}.pkl")


#MODEL EVALUATION

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
        "F1-Score":  f1_score(y_test, y_pred),
        "ROC-AUC":   roc_auc_score(y_test, y_proba)
    }

# Load the trained XGBoost model and evaluate it
best_model = joblib.load("models/XGBoost.pkl")
logistic_model = joblib.load("models/Logistic_Regression.pkl")
decision_tree_model = joblib.load("models/Decision_Tree.pkl")
random_forest_model = joblib.load("models/Random_Forest.pkl")
gradient_boosting_model = joblib.load("models/Gradient_Boosting.pkl")
print(evaluate(best_model, X_test, y_test))
print(evaluate(logistic_model, X_test, y_test))
print(evaluate(decision_tree_model, X_test, y_test))
print(evaluate(random_forest_model, X_test, y_test))
print(evaluate(gradient_boosting_model, X_test, y_test))

#EXPLAINAIBILITY
# SHAP for XGBoost (best-supported combination)
# Explainability with SHAP
# explainer = shap.Explainer(best_model)
# shap_values = explainer(X_test)

# # Summary plot (global importance)
# shap.summary_plot(shap_values, X_test, plot_type="bar")

# # Beeswarm plot (direction of impact)
# shap.summary_plot(shap_values, X_test)

# # Dependence plot for a feature (Age)
# shap.dependence_plot("Age", shap_values.values, X_test)