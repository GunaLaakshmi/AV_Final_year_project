# -------------------------
# 1. Import Libraries
# -------------------------
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_curve, auc
)
from imblearn.over_sampling import SMOTE

from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier
from catboost import CatBoostClassifier

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.utils import to_categorical

# -------------------------
# 2. Load Dataset
# -------------------------
data = pd.read_csv('1.csv')  # Replace with your dataset
X = data.drop('Label', axis=1)
y = data['Label']

# -------------------------
# 3. Preprocess Features
# -------------------------
categorical_columns = X.select_dtypes(include=['object']).columns
numerical_columns = X.select_dtypes(include=['float64', 'int64']).columns

# Label encode categorical columns
for col in categorical_columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# -------------------------
# 4. Balance Dataset with SMOTE
# -------------------------
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y_encoded)

print("Balanced class distribution:")
print(pd.Series(y_resampled).value_counts())

# -------------------------
# 5. Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
)

# -------------------------
# 6. Scale Features
# -------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, 'scaler_fused.sav')

# -------------------------
# 7. Prepare RNN data
# -------------------------
num_classes = len(np.unique(y_resampled))
y_train_rnn = to_categorical(y_train, num_classes=num_classes)
y_test_rnn = to_categorical(y_test, num_classes=num_classes)

# RNN input must be 3D: (samples, timesteps, features)
X_train_rnn = np.expand_dims(X_train_scaled, axis=1)  # timesteps=1
X_test_rnn = np.expand_dims(X_test_scaled, axis=1)

# -------------------------
# 8. Build & Train RNN
# -------------------------
rnn_model = Sequential()
rnn_model.add(LSTM(64, input_shape=(X_train_rnn.shape[1], X_train_rnn.shape[2]), return_sequences=True))
rnn_model.add(LSTM(32))
rnn_model.add(Dense(num_classes, activation='softmax'))
rnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

rnn_model.fit(X_train_rnn, y_train_rnn, epochs=10, batch_size=32, verbose=1, validation_data=(X_test_rnn, y_test_rnn))

# -------------------------
# 9. Train Other Models
# -------------------------
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

adaboost = AdaBoostClassifier(n_estimators=50, random_state=42)
adaboost.fit(X_train_scaled, y_train)

catboost = CatBoostClassifier(iterations=50, learning_rate=0.1, depth=6, verbose=0)
catboost.fit(X_train_scaled, y_train)

# -------------------------
# 10. Fused / Ensemble Prediction
# -------------------------
def fused_predict(X):
    rnn_pred = rnn_model.predict(np.expand_dims(X, axis=1))
    knn_pred = knn.predict_proba(X)
    adaboost_pred = adaboost.predict_proba(X)
    catboost_pred = catboost.predict_proba(X)
    
    final_pred = 0.25*rnn_pred + 0.25*knn_pred + 0.25*adaboost_pred + 0.25*catboost_pred
    return np.argmax(final_pred, axis=1), final_pred

y_pred_fused, y_pred_probs_fused = fused_predict(X_test_scaled)


fused_model = {
    'scaler': scaler,
    'rnn_model': rnn_model,
    'knn': knn,
    'adaboost': adaboost,
    'catboost': catboost,
    'label_encoder': label_encoder
}
joblib.dump(fused_model, 'fused_model.pkl')
print("Fused model saved as 'fused_model.pkl'.")

# -------------------------
# 11. Evaluate Fused Model
# -------------------------
accuracy_fused = accuracy_score(y_test, y_pred_fused)
print(f"Fused Model Overall Accuracy: {accuracy_fused:.2f}")

# Confusion matrix
cm_fused = confusion_matrix(y_test, y_pred_fused)
plt.figure(figsize=(10, 8))
sns.heatmap(cm_fused, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.title("Fused Model Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Classification report
print("Fused Model Classification Report:")
print(classification_report(y_test, y_pred_fused, target_names=label_encoder.classes_))

# -------------------------
# 12. ROC Curves
# -------------------------
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

y_test_bin = label_binarize(y_test, classes=np.arange(num_classes))
plt.figure(figsize=(8, 6))

for i in range(num_classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs_fused[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{label_encoder.classes_[i]} (AUC={roc_auc:.2f})")

plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Fused Model ROC Curve")
plt.legend(loc="lower right")
plt.show()

# -------------------------
# 13. Save Fused Model
# -------------------------

