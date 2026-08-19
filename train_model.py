# train_model.py
import pickle
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

np.random.seed(42)
n_samples = 1000

# Generate alternative data inputs
momo_monthly_vol = np.random.exponential(scale=3500, size=n_samples) + 500  # GHS
momo_trans_count = np.random.poisson(lam=28, size=n_samples)
airtime_monthly = np.random.gamma(shape=2, scale=35, size=n_samples)        # GHS
utility_on_time_ratio = np.random.beta(a=5, b=2, size=n_samples)            # 0.0 to 1.0
susu_contributions = np.random.choice([0, 100, 200, 500], size=n_samples, p=[0.3, 0.4, 0.2, 0.1])
months_active_momo = np.random.randint(3, 60, size=n_samples)

data = pd.DataFrame({
    'momo_monthly_vol_ghs': np.round(momo_monthly_vol, 2),
    'momo_trans_count': momo_trans_count,
    'airtime_monthly_ghs': np.round(airtime_monthly, 2),
    'utility_on_time_ratio': np.round(utility_on_time_ratio, 2),
    'susu_monthly_ghs': susu_contributions,
    'months_active_momo': months_active_momo
})

# Define default probability (Target: 1 = Good Risk/Approve, 0 = High Risk/Default)
# Higher MoMo volume, reliable utility payments, and Susu activity increase approval chances
# Updated logit calculation with a lower intercept
logit = (
    -5.5 
    + 0.0003 * data['momo_monthly_vol_ghs']
    + 0.02 * data['momo_trans_count']
    + 0.01 * data['airtime_monthly_ghs']
    + 2.0 * data['utility_on_time_ratio']
    + 0.001 * data['susu_monthly_ghs']
    + 0.015 * data['months_active_momo']
)

prob_good = 1 / (1 + np.exp(-logit))

# Option A: Threshold at median to guarantee a 50/50 class split
data['target_credit_good'] = (prob_good > np.median(prob_good)).astype(int)

# Verify both classes exist before splitting
print("Class Distribution:\n", data['target_credit_good'].value_counts())

# Train XGBoost Model
X = data.drop(columns=['target_credit_good'])
y = data['target_credit_good']

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2, stratify=y)

model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.05,
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train, y_train)

# Output evaluation metrics
y_preds = model.predict(X_test)
y_probs = model.predict_proba(X_test)[:, 1]
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_probs):.4f}")
print(classification_report(y_test, y_preds))

# Save artifacts
with open('momo_credit_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('model_features.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

print("Model and features saved successfully.")