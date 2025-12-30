from flask import Flask, render_template, request
# import pickle
import joblib
import numpy as np

app = Flask(__name__)

# Load the model, encoders, and feature order
with open("../models/model.pkl", "rb") as f:
    model = joblib.load(f)

with open("../models/encoders.pkl", "rb") as f:
    encoders = joblib.load(f)

with open("../models/features.pkl", "rb") as f:
    feature_order = joblib.load(f)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        airline = request.form["airline"]
        flight = request.form["flight"]
        source_city = request.form["source_city"]
        departure_time = request.form["departure_time"]
        stops = int(request.form["stops"])
        arrival_time = request.form["arrival_time"]
        destination_city = request.form["destination_city"]
        duration = float(request.form["duration"])

        input_data = {
            "airline": airline,
            "flight": flight,
            "source_city": source_city,
            "departure_time": departure_time,
            "stops": stops,
            "arrival_time": arrival_time,
            "destination_city": destination_city,
            "duration": duration,
            "class": request.form["class"]
        }

        encoded_data = []
        for feature in feature_order:
            if feature in encoders:  # Categorical
                encoded_data.append(encoders[feature].transform([input_data[feature]])[0]
                                    if input_data[feature] in encoders[feature].classes_
                                    else -1)
            else:  # Numerical
                encoded_data.append(input_data[feature])

        prediction = model.predict([encoded_data])[0]
        prediction = round(prediction, 2)

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
