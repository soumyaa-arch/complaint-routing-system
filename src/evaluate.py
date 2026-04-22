import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from src.preprocess import preprocess_complaints

# Load data
df = pd.read_csv('data/complaint_history.csv')

X = preprocess_complaints(df)

# Load models
priority_model = joblib.load('models/priority_model.pkl')
eta_model = joblib.load('models/eta_model.pkl')
encoder = joblib.load('models/priority_encoder.pkl')

# -------- PRIORITY -------- #
y_true = encoder.transform(df['priority'])
y_pred = priority_model.predict(X)

accuracy = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred, average='weighted')

# -------- ETA -------- #
y_true_eta = df['eta_days']
y_pred_eta = eta_model.predict(X)

mae = mean_absolute_error(y_true_eta, y_pred_eta)

print("\n📊 EVALUATION RESULTS")
print("-----------------------------")
print(f"Accuracy (Priority): {accuracy:.2f}")
print(f"F1 Score: {f1:.2f}")
print(f"MAE (ETA): {mae:.2f}")