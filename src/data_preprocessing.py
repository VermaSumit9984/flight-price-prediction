import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os
import joblib

# Path to save LabelEncoders
ENCODER_PATH = "../models/encoders.pkl"  # relative to src folder

def load_and_preprocess_data(file_path):
    """
    Loads and preprocesses flight data from a CSV file.
    Converts duration and stops to numeric.
    Encodes categorical columns using LabelEncoder.
    Saves encoders for future prediction.
    Returns: X_train, X_test, y_train, y_test
    """

    # ----------------------------
    # Load CSV
    # ----------------------------
    df = pd.read_csv(file_path)

    # Drop index column if exists
    if 'index' in df.columns:
        df.drop(['index'], axis=1, inplace=True)

    # Fill missing values
    df.ffill(inplace=True)

    # ----------------------------
    # Convert duration to total minutes
    # ----------------------------
    def convert_duration_to_minutes(duration_str):
        duration_str = str(duration_str).strip()
        hours = 0
        minutes = 0

        if 'h' in duration_str:
            parts = duration_str.split('h')
            hours = int(parts[0].strip())
            if 'm' in parts[1]:
                minutes = int(parts[1].replace('m', '').strip())
        elif 'm' in duration_str:
            minutes = int(duration_str.replace('m', '').strip())

        return hours * 60 + minutes

    df['duration'] = df['duration'].apply(convert_duration_to_minutes)

    # ----------------------------
    # Convert stops to numeric
    # ----------------------------
    def convert_stops(stops_str):
        stops_str = str(stops_str).lower().strip()
        word_to_num = {
            'non-stop': 0,
            'zero': 0,
            'one': 1,
            'two': 2,
            'three': 3,
            'four': 4
        }

        if any(char.isdigit() for char in stops_str):
            return int(stops_str.split(' ')[0])
        elif stops_str in word_to_num:
            return word_to_num[stops_str]
        else:
            return 0

    df['stops'] = df['stops'].apply(convert_stops)

    # ----------------------------
    # Encode categorical columns
    # ----------------------------
    cat_cols = [
        'airline', 'flight', 'source_city', 'destination_city',
        'class', 'departure_time', 'arrival_time'
    ]

    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    # Save encoders for future predictions
    os.makedirs(os.path.dirname(ENCODER_PATH), exist_ok=True)
    joblib.dump(le_dict, ENCODER_PATH)
    print(f"✅ Encoders saved successfully at {ENCODER_PATH}")

    # ----------------------------
    # Separate features and target
    # ----------------------------
    X = df.drop(['price'], axis=1)
    y = df['price']

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test
