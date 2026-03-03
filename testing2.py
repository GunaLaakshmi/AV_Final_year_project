import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

# -------------------------
# 1. Load the fused model
# -------------------------
fused_model = joblib.load("fused_model.pkl")
scaler = fused_model['scaler']
rnn_model = fused_model['rnn_model']
knn = fused_model['knn']
adaboost = fused_model['adaboost']
catboost = fused_model['catboost']
label_encoder = fused_model['label_encoder']

# -------------------------
# 2. Load the test data
# -------------------------
test_data = pd.read_csv('test.csv')  # Replace with your dataset

# Separate features (if test.csv has a 'Label' column, drop it)
if 'Label' in test_data.columns:
    X_test = test_data.drop('Label', axis=1)
else:
    X_test = test_data.copy()

# -------------------------
# 3. Preprocess features
# -------------------------
# Encode categorical columns
categorical_columns = X_test.select_dtypes(include=['object']).columns
for col in categorical_columns:
    le = LabelEncoder()
    X_test[col] = le.fit_transform(X_test[col])  # You can also use the same encoding from training

# Standardize numerical features
X_test_scaled = scaler.transform(X_test)

# -------------------------
# 4. Prediction function
# -------------------------
def fused_predict(X):
    # RNN predictions
    rnn_pred = rnn_model.predict(np.expand_dims(X, axis=1))  # timesteps=1
    # Other models
    knn_pred = knn.predict_proba(X)
    adaboost_pred = adaboost.predict_proba(X)
    catboost_pred = catboost.predict_proba(X)
    
    # Weighted average
    final_pred = 0.25*rnn_pred + 0.25*knn_pred + 0.25*adaboost_pred + 0.25*catboost_pred
    return np.argmax(final_pred, axis=1)

# -------------------------
# 5. Make predictions
# -------------------------
y_pred = fused_predict(X_test_scaled)

# Decode predicted labels
decoded_predictions = label_encoder.inverse_transform(y_pred)

# Add predictions to test data
test_data['Predicted Attack Type'] = decoded_predictions

# Save results
test_data.to_csv("test_results_with_predictions.csv", index=False)
print("Predictions saved to 'test_results_with_predictions.csv'.")

# Display first few predictions
print(test_data[['Predicted Attack Type']].head())
