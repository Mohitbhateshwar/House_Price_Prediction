"""Train and evaluate house-price regression models."""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "house_price_prediction_dataset.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
TARGET = "price_lakhs"
RANDOM_STATE = 42


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    # Remove duplicate rows before splitting.
    df = df.drop_duplicates().copy()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01, max_iter=20000),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE, max_depth=12),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1,
            min_samples_leaf=2
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1,
            min_samples_leaf=2
        )
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    results = []
    fitted_models = {}

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mse = mean_squared_error(y_test, predictions)
        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2_score(y_test, predictions)
        })
        fitted_models[name] = pipeline
        print(f"{name}: R2={results[-1]['R2']:.4f}, RMSE={results[-1]['RMSE']:.2f}")

    results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
    results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_models[best_name]

    # Tune the leading tree-ensemble model when it is the best performer.
    # The full preprocessing pipeline remains inside CV to avoid leakage.
    if best_name == "Random Forest":
        param_grid = {
            "model__n_estimators": [200, 300],
            "model__max_depth": [None, 12, 18],
            "model__min_samples_leaf": [1, 2, 4]
        }
        search = GridSearchCV(
            best_pipeline, param_grid, cv=3,
            scoring="neg_mean_absolute_error", n_jobs=-1
        )
        search.fit(X_train, y_train)
        best_pipeline = search.best_estimator_
        best_name = "Tuned Random Forest"
        print("Best tuning parameters:", search.best_params_)

    final_predictions = best_pipeline.predict(X_test)
    final_mse = mean_squared_error(y_test, final_predictions)
    final_metrics = {
        "selected_model": best_name,
        "MAE": float(mean_absolute_error(y_test, final_predictions)),
        "MSE": float(final_mse),
        "RMSE": float(np.sqrt(final_mse)),
        "R2": float(r2_score(y_test, final_predictions)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test))
    }

    joblib.dump(best_pipeline, MODEL_DIR / "house_price_model.pkl")
    with open(REPORT_DIR / "best_model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=4)

    prediction_report = pd.DataFrame({
        "actual_price_lakhs": y_test.to_numpy(),
        "predicted_price_lakhs": final_predictions
    })
    prediction_report.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    print("\nFinal model metrics:")
    print(json.dumps(final_metrics, indent=4))
    print(f"\nSaved model to: {MODEL_DIR / 'house_price_model.pkl'}")


if __name__ == "__main__":
    main()
