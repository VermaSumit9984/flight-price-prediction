import os
import joblib
import pandas as pd

# ✅ Correct paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "../models/model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "../models/encoders.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "../models/features.pkl")


def safe_label_transform(le, value, col):
    """Safely transform unseen categorical values."""
    if str(value) not in le.classes_:
        print(f"⚠️ Warning: '{value}' not seen in training data for '{col}'. Assigning default value (-1).")
        return -1
    else:
        return le.transform([str(value)])[0]


def predict_price(input_data):
    """Predict flight price based on input features."""
    # Load model, encoders, and feature order
    model = joblib.load(MODEL_PATH)
    le_dict = joblib.load(ENCODER_PATH)
    features = joblib.load(FEATURES_PATH) if os.path.exists(FEATURES_PATH) else None

    # Handle categorical encoding safely
    for col, le in le_dict.items():
        if col in input_data:
            input_data[col] = safe_label_transform(le, input_data[col], col)

    # Convert duration to minutes
    if 'duration' in input_data:
        duration_str = str(input_data['duration']).strip()
        hours = 0
        minutes = 0
        if 'h' in duration_str:
            parts = duration_str.split('h')
            hours = int(parts[0].strip())
            if len(parts) > 1 and 'm' in parts[1]:
                minutes = int(parts[1].replace('m', '').strip())
        elif 'm' in duration_str:
            minutes = int(duration_str.replace('m', '').strip())
        input_data['duration'] = hours * 60 + minutes

    # Convert stops
    if 'stops' in input_data:
        stops_str = str(input_data['stops']).lower().strip()
        word_to_num = {'non-stop': 0, 'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4}
        if any(char.isdigit() for char in stops_str):
            input_data['stops'] = int(stops_str.split(' ')[0])
        elif stops_str in word_to_num:
            input_data['stops'] = word_to_num[stops_str]
        else:
            input_data['stops'] = 0

    # Convert to DataFrame
    df = pd.DataFrame([input_data])

    # Ensure correct column order
    if features:
        for col in features:
            if col not in df.columns:
                df[col] = 0  # add missing columns with default 0
        df = df[features]  # reorder columns

    # Make prediction
    prediction = model.predict(df)
    return round(prediction[0], 2)


if __name__ == "__main__":
    # Example input
    sample_input = {
        'airline': 'IndiGo',
        'flight': '6E-123',
        'source_city': 'Delhi',
        'destination_city': 'Mumbai',
        'class': 'Economy',
        'departure_time': 'Morning',
        'arrival_time': 'Afternoon',
        'stops': 'Non-stop',
        'duration': '2h 0m',
        'days_left': 10
    }

    price = predict_price(sample_input)
    print("Predicted Flight Price:", price)
