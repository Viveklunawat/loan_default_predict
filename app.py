import joblib
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)
model = joblib.load("model.pkl")


@app.route('/')
def home():
    return "Prediction of Loan default"


@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        data = request.get_json()
        employ = data['employ']
        address = data['address']
        income = data['income']
        debtinc = data['debtinc']
        creddebt = data['creddebt']
        othdebt = data['othdebt']

        inpu = np.array([[employ, address, income, debtinc, creddebt, othdebt]])
        prediction = model.predict(inpu)

        if int(prediction) == 1:
            return jsonify({"Prediction": "The person will default"})
        else:
            return jsonify({"Prediction": "The person will not default"})


if __name__ == '__main__':
    app.run(debug=True)