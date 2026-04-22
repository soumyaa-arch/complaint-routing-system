import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from src.preprocess import preprocess_complaints

# Load data
df = pd.read_csv('data/complaint_history.csv')

# Features
X = preprocess_complaints(df)

# ------------------ PRIORITY MODEL ------------------
le_priority = LabelEncoder()
y_priority = le_priority.fit_transform(df['priority'])

clf = LogisticRegression(max_iter=200)
clf.fit(X, y_priority)

joblib.dump(clf, 'models/priority_model.pkl')
joblib.dump(le_priority, 'models/priority_encoder.pkl')

# ------------------ ETA MODEL ------------------
y_eta = df['eta_days']

reg = RandomForestRegressor()
reg.fit(X, y_eta)

joblib.dump(reg, 'models/eta_model.pkl')

print("✅ Models trained and saved")