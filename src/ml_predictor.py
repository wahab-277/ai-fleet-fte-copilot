import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MODEL_PATH = "models/cost_predictor.pkl"


def train_cost_model(data_path: str = "data/fleet_clean.csv", model_path: str = MODEL_PATH) -> dict:
    """
    Fleet data par RandomForestRegressor train karta hai aur pipeline ko models/ mein save karta hai.
    """
    df = pd.read_csv(data_path)

    feature_cols = ["mileage_km", "days_since_oil", "part_replaced"]
    target_col = "repair_cost_pkr"

    X = df[feature_cols]
    y = df[target_col]

    # Text column (part_replaced) ko numbers mein badalne ke liye OneHotEncoder
    preprocessor = ColumnTransformer(
        transformers=[
            ("part", OneHotEncoder(handle_unknown="ignore"), ["part_replaced"]),
        ],
        remainder="passthrough",  # mileage_km aur days_since_oil waise hi rahenge
    )

    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipeline, model_path)

    return {"mae_pkr": round(mae, 2), "r2": round(r2, 3), "model_path": model_path}


def predict_repair_cost(
    mileage_km: float,
    days_since_oil: float,
    part_replaced: str,
    model_path: str = MODEL_PATH,
) -> float:
    """
    Saved model load kar ke ek bike/part ka estimated repair cost return karta hai.
    """
    pipeline = joblib.load(model_path)
    sample = pd.DataFrame([{
        "mileage_km": mileage_km,
        "days_since_oil": days_since_oil,
        "part_replaced": part_replaced,
    }])
    prediction = pipeline.predict(sample)[0]
    return round(float(prediction), 2)


if __name__ == "__main__":
    metrics = train_cost_model()
    print("Training complete:", metrics)

    sample_cost = predict_repair_cost(
        mileage_km=48000,
        days_since_oil=65,
        part_replaced="Chain Set",
    )
    print("Sample prediction (48k km, 65 days, Chain Set): PKR", sample_cost)