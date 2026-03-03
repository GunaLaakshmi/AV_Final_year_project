import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
import torch
from transformers import pipeline
from transformers import GPT2LMHeadModel, GPT2Tokenizer
# Load the fused model
fused_model = joblib.load("fused_model.pkl")
scaler = fused_model['scaler']
rnn_model = fused_model['rnn_model']
knn = fused_model['knn']
adaboost = fused_model['adaboost']
catboost = fused_model['catboost']
label_encoder = fused_model['label_encoder']

# Load a Generative AI model from Hugging Face
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2")



def generate_gpt2_response(input_text):
    input_ids = tokenizer.encode(input_text, return_tensors='pt')
    attention_mask = torch.ones_like(input_ids)  # Create an attention mask

    output = gpt2_model.generate(input_ids, 
                                 attention_mask=attention_mask,  # Set attention mask
                                 max_length=150, 
                                 num_return_sequences=1, 
                                 no_repeat_ngram_size=2,
                                 pad_token_id=tokenizer.eos_token_id)  # Set padding token

    return tokenizer.decode(output[0], skip_special_tokens=True)

test_data = pd.read_csv("test.csv")  # Replace with your test CSV file

# Preprocess categorical columns
categorical_cols = ['protocol_type', 'service', 'flag']
test_data_encoded = pd.get_dummies(test_data, columns=categorical_cols)

# Align test data with training features
missing_cols = set(fused_model['scaler'].feature_names_in_) - set(test_data_encoded.columns)
for col in missing_cols:
    test_data_encoded[col] = 0
test_data_encoded = test_data_encoded[fused_model['scaler'].feature_names_in_]

# Standardize test data
X_test_scaled = scaler.transform(test_data_encoded)

# Function to predict attack type
def fused_predict(X):
    rnn_pred = rnn_model.predict(np.expand_dims(X, axis=-1))  # Softmax probabilities
    knn_pred = knn.predict_proba(X)  # Probabilities
    adaboost_pred = adaboost.predict_proba(X)  # Probabilities
    catboost_pred = catboost.predict_proba(X)  # Probabilities

    # Weighted averaging
    final_pred = (0.25 * rnn_pred + 0.25 * knn_pred + 0.25 * adaboost_pred + 0.25 * catboost_pred)
    return np.argmax(final_pred, axis=1)

# Function to generate AI-based cybersecurity remedies
def get_attack_remedy(attack_type):
    prompt = (
        f"A system detected a '{attack_type}' cyberattack. Provide a detailed cybersecurity remedy, "
        f"including mitigation steps, prevention techniques, and recovery methods."
    )
    response = generate_gpt2_response(prompt)
    print(f"Prompt: {prompt}\nResponse: {response}")
    return response



# Make predictions
y_pred = fused_predict(X_test_scaled)
decoded_predictions = label_encoder.inverse_transform(y_pred)

# Generate AI-based remedies
test_data['Predicted Attack Type'] = decoded_predictions
test_data['AI-Generated Remedy'] = test_data['Predicted Attack Type'].apply(get_attack_remedy)

# Save results
test_data.to_csv("test_results_with_predictions.csv", index=False)
print("Predictions and remedies saved to 'test_results_with_predictions.csv'.")

# Display sample results
print(test_data[['Predicted Attack Type', 'AI-Generated Remedy']].head())
