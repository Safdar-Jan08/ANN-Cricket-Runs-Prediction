
import os
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from flask import Flask, render_template, request

app = Flask(__name__)

# Project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load ANN model
model = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "ann_model.keras")
)

# Load scaler
scaler = joblib.load(
    os.path.join(BASE_DIR, "scaler.pkl")
)

# Load training feature columns
with open(os.path.join(BASE_DIR, "feature_columns.json"), "r") as f:
    feature_columns = json.load(f)

# Load dropdown options
with open(os.path.join(BASE_DIR, "input_options.json"), "r") as f:
    input_options = json.load(f)

# Clean dropdown values
for key in input_options:
    input_options[key] = [
        str(value).strip() for value in input_options[key]
    ]


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None
    submitted = {}

    if request.method == "POST":

        try:
            # Get values from HTML form
            batsman = request.form.get("Batsman", "").strip()
            opposition = request.form.get("Opposition", "").strip()
            ground = request.form.get("Ground", "").strip()
            year_text = request.form.get("Year", "").strip()
            month_text = request.form.get("Month", "").strip()

            submitted = {
                "Batsman": batsman,
                "Opposition": opposition,
                "Ground": ground,
                "Year": year_text,
                "Month": month_text
            }

            # Check empty fields
            if not all(submitted.values()):
                raise ValueError("Please fill in all fields.")

            # Validate batsman
            if batsman not in input_options["Batsman"]:
                raise ValueError(
                    "Invalid batsman. Please select from the dropdown."
                )

            # Validate opposition
            if opposition not in input_options["Opposition"]:
                raise ValueError(
                    "Invalid opposition. Please select from the dropdown."
                )

            # Validate ground
            if ground not in input_options["Ground"]:
                raise ValueError(
                    "Invalid ground. Please select from the dropdown."
                )

            # Convert numerical values
            year = int(year_text)
            month = int(month_text)

            if year < 1900 or year > 2100:
                raise ValueError("Please enter a valid year.")

            if month < 1 or month > 12:
                raise ValueError("Month must be between 1 and 12.")

            # Prepare input data
            input_data = pd.DataFrame([{
                "Batsman": batsman,
                "Opposition": opposition,
                "Ground": ground,
                "Year": year,
                "Month": month
            }])

            # Apply one-hot encoding
            input_encoded = pd.get_dummies(
                input_data,
                columns=["Batsman", "Opposition", "Ground"],
                dtype=int
            )

            # Match training columns
            input_encoded = input_encoded.reindex(
                columns=feature_columns,
                fill_value=0
            )

            # Apply scaler to Year and Month
            input_encoded[["Year", "Month"]] = scaler.transform(
                input_encoded[["Year", "Month"]]
            )

            # Convert to NumPy array
            input_array = input_encoded.to_numpy(
                dtype=np.float32
            )

            # ANN prediction
            result = model.predict(
                input_array,
                verbose=0
            )

            prediction = round(float(result.reshape(-1)[0]), 2)

            # Do not display negative predicted runs
            prediction = max(0, prediction)

        except ValueError as e:
            error = str(e)

        except Exception as e:
            print("APPLICATION ERROR:", repr(e))
            error = "Prediction failed. Please check the application files."

    return render_template(
        "index.html",
        input_options=input_options,
        prediction=prediction,
        error=error,
        submitted=submitted
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
