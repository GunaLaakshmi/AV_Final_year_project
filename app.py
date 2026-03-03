from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
import os
import re

# -------------------------
# Flask App Setup
# -------------------------
app = Flask(__name__)
app.secret_key = "vehicle_ids_secret_key"

# -------------------------
# Database Configuration
# -------------------------
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# -------------------------
# User Model
# -------------------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(50), nullable=False)

# -------------------------
# Load Fused Model
# -------------------------
fused_model = joblib.load("fused_model.pkl")
scaler = fused_model['scaler']
rnn_model = fused_model['rnn_model']
knn = fused_model['knn']
adaboost = fused_model['adaboost']
catboost = fused_model['catboost']
label_encoder = fused_model['label_encoder']

# -------------------------
# Fused Prediction Function
# -------------------------
def fused_predict(X):
    rnn_pred = rnn_model.predict(np.expand_dims(X, axis=1))
    knn_pred = knn.predict_proba(X)
    adaboost_pred = adaboost.predict_proba(X)
    catboost_pred = catboost.predict_proba(X)

    final_pred = (
        0.25 * rnn_pred +
        0.25 * knn_pred +
        0.25 * adaboost_pred +
        0.25 * catboost_pred
    )
    return np.argmax(final_pred, axis=1)

# -------------------------
# Routes
# -------------------------
@app.route('/')
def index():
    if 'username' in session:
        return redirect(url_for('upload'))
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login():
    username = request.form['username']
    password = request.form['password']

    user = User.query.filter_by(username=username, password=password).first()
    if user:
        session['username'] = username
        return redirect(url_for('upload'))

    flash("Invalid username or password")
    return redirect(url_for('index'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if User.query.filter_by(username=username).first():
            flash("Username already exists")
            return redirect(url_for('register'))

        new_user = User(username=username, password=password)
        db.session.add(new_user)
        db.session.commit()

        flash("Registration successful! Please login.")
        return redirect(url_for('index'))

    return render_template('register.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'username' not in session:
        flash("Please login first!")
        return redirect(url_for('index'))

    if request.method == 'POST':
        file = request.files.get('file')

        if not file or file.filename == '':
            flash("Please upload a valid CSV file")
            return redirect(request.url)

        # Read CSV
        test_data = pd.read_csv(file)

        # Prepare features
        X_test = test_data.drop('Label', axis=1, errors='ignore')

        # Encode categorical columns
        categorical_columns = X_test.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            le = LabelEncoder()
            X_test[col] = le.fit_transform(X_test[col])

        # Align columns with scaler
        for col in scaler.feature_names_in_:
            if col not in X_test.columns:
                X_test[col] = 0

        X_test = X_test[scaler.feature_names_in_]
        X_test_scaled = scaler.transform(X_test)

        # Predict
        y_pred = fused_predict(X_test_scaled)
        decoded_predictions = label_encoder.inverse_transform(y_pred)

        # Add predictions to DataFrame
        test_data['Predicted Attack Type'] = decoded_predictions

        # ----------- SUMMARY STATS -----------
        total_packets = len(test_data)
        total_intrusions = test_data[test_data['Predicted Attack Type'] != 'Normal'].shape[0]
        attack_counts = test_data['Predicted Attack Type'].value_counts().to_dict()
        attack_counts.setdefault('Dos', 0)
        attack_counts.setdefault('Gear', 0)
        attack_counts.setdefault('Normal', 0)

        # ----------- COLOR-CODED PREDICTIONS -----------
        # Convert DataFrame to HTML with escape=False
        table_html = test_data.to_html(
            classes="table table-striped table-hover",
            index=False,
            escape=False
        )

        # Replace <td> of predictions with <td class="prediction"> for coloring
        table_html = re.sub(
            r'<td>(Dos|Gear|Normal)</td>',
            r'<td class="prediction">\1</td>',
            table_html
        )

        return render_template(
            "results.html",
            tables=table_html,
            total_packets=total_packets,
            total_intrusions=total_intrusions,
            attack_counts=attack_counts
        )

    return render_template('upload.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('index'))

# -------------------------
# Run App
# -------------------------
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
