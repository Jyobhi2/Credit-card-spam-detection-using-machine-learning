# CREDIT CARD FRAUD DETECTION SYSTEM
# Author: [Your Name]
# Description: ML model to detect fraudulent transactions

# 1️⃣ Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from imblearn.over_sampling import SMOTE
import joblib

# 2️⃣ Load Dataset
df = pd.read_csv("creditcard.csv")  # Make sure this file is in the same folder
print("✅ Data Loaded Successfully!")
print(df.head())

# 3️⃣ Data Understanding
print("\nDataset shape:", df.shape)
print("Fraud count:\n", df['Class'].value_counts())

# 4️⃣ Check for Missing Values
print("\nMissing values in each column:\n", df.isnull().sum())

# 5️⃣ Handle Missing Values
df = df.dropna(subset=['Class'])  # drop rows with missing target
X = df.drop(['Class'], axis=1)
y = df['Class'].dropna().astype(int)
X = X.fillna(0)  # Fill any missing feature values with 0

print("\nMissing values after cleaning:", df.isnull().sum().sum())
print("Unique target values:", y.unique())

# 6️⃣ Feature Scaling
scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X['Amount'].values.reshape(-1,1))
X['Time'] = scaler.fit_transform(X['Time'].values.reshape(-1,1))

# 7️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 8️⃣ Handle Class Imbalance with SMOTE
print("\nBefore SMOTE:", y_train.value_counts())
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print("After SMOTE:", y_train_res.value_counts())

# 9️⃣ Model Training (Random Forest)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_res, y_train_res)
print("\n✅ Model Trained Successfully!")

# 🔟 Predictions on Test Set
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

# 1️⃣1️⃣ Evaluation
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
roc_auc = roc_auc_score(y_test, y_prob)
print("✅ ROC-AUC Score:", roc_auc)

# 1️⃣2️⃣ Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# 1️⃣3️⃣ ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr, label=f'ROC Curve (AUC={roc_auc:.2f})')
plt.plot([0,1], [0,1], linestyle='--', color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Fraud Detection')
plt.legend()
plt.show()

# 1️⃣4️⃣ Save Model
joblib.dump(model, "fraud_detection_model.pkl")
print("\n💾 Model saved as fraud_detection_model.pkl")

# 1️⃣5️⃣ Predict New Transaction
# Example: Replace values with actual transaction data
new_transaction = {
    'Time': 50000,
    'V1': -1.359807134,
    'V2': -0.072781173,
    'V3': 2.536346738,
    'V4': 1.378155224,
    'V5': -0.338320769,
    'V6': 0.462387778,
    'V7': 0.239598554,
    'V8': 0.098697901,
    'V9': 0.363786969,
    'V10': 0.090794172,
    'V11': -0.551599533,
    'V12': -0.617800855,
    'V13': -0.991389847,
    'V14': -0.311169354,
    'V15': 1.468176972,
    'V16': -0.470400525,
    'V17': 0.207971242,
    'V18': 0.025790581,
    'V19': 0.40399296,
    'V20': 0.251412098,
    'V21': -0.018306778,
    'V22': 0.277837575,
    'V23': -0.11047391,
    'V24': 0.066928075,
    'V25': 0.128539358,
    'V26': -0.189114843,
    'V27': 0.133558376,
    'V28': -0.021053053,
    'Amount': 149.62
}

new_df = pd.DataFrame([new_transaction])
new_df['Amount'] = scaler.transform(new_df['Amount'].values.reshape(-1,1))
new_df['Time'] = scaler.transform(new_df['Time'].values.reshape(-1,1))

prediction = model.predict(new_df)[0]
prediction_prob = model.predict_proba(new_df)[0][1]

if prediction == 1:
    print(f"⚠️ Fraud Detected! Probability: {prediction_prob:.2f}")
else:
    print(f"✅ Transaction is Safe. Probability of Fraud: {prediction_prob:.2f}")
