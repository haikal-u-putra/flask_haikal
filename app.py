from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Memuat model dan scaler yang sudah ditraining
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

model_names = {"Decision Tree": "dtc"}

@app.route('/')
def index():
    return render_template('index.html', model_names=model_names)

@app.route('/predict', methods=['POST'])
def predict():
    data = {
        'Pregnancies': int(request.form['pregnancies']),
        'Glucose': int(request.form['glucose']),
        'BloodPressure': int(request.form['blood_pressure']),
        'SkinThickness': int(request.form['skin_thickness']),
        'Insulin': int(request.form['insulin']),
        'BMI': float(request.form['bmi']),
        'DiabetesPedigreeFunction': float(request.form['diabetes_pedigree_function']),
        'Age': int(request.form['age'])
    }
    df = pd.DataFrame(data, index=[0])
    X = scaler.transform(df)
    prediction = model.predict(X)[0]

    if prediction == 1:
        hasil = "Diabetic"
    else:
        hasil = "Non-Diabetic"

    return render_template('index.html', prediction=hasil, model_names=model_names)

if __name__ == '__main__':
    app.run(debug=True)