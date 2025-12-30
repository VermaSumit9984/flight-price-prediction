import os
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from data_preprocessing import load_and_preprocess_data

# ----------------------------
# Paths
# ----------------------------
DATA_PATH = "../data/airlines_flights_data.csv" # path to your CSV
MODEL_PATH = "../models/model.pkl"
FEATURES_PATH = "../models/features.pkl"


def train_model():
    """
    Train a Random Forest model on flight price data.
    Saves the trained model and feature order for consistent prediction.
    """
    print("🚀 Training model...")

    # Load and preprocess the dataset
    X_train, X_test, y_train, y_test = load_and_preprocess_data(DATA_PATH)

    # ----------------------------
    # Train the model
    # ----------------------------
    model = RandomForestRegressor(
        n_estimators=200, 
        random_state=42,
        max_depth=15,
        min_samples_split=4,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # ----------------------------
    # Evaluate performance
    # ----------------------------
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n📊 Model Performance:")
    print(f"MAE: {mae}")
    print(f"MSE: {mse}")
    print(f"R2 Score: {r2}")

    # ----------------------------
    # Save model and features
    # ----------------------------
    os.makedirs("../models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(list(X_train.columns), FEATURES_PATH)

    print(f"\n✅ Model saved successfully at {MODEL_PATH}")
    print(f"✅ Feature order saved successfully at {FEATURES_PATH}")


if __name__ == "__main__":
    train_model()
