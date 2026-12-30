from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Automobile.csv"
MODEL_PATH = BASE_DIR / "models" / "automobile_price_model.joblib"

NUMERIC_COLUMNS = [
    "normalized-losses",
    "bore",
    "stroke",
    "horsepower",
    "peak-rpm",
    "price",
]

CYLINDER_MAP = {
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "eight": 8,
    "twelve": 12,
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["price"]).drop_duplicates().copy()
    df["cylinders"] = df["num-of-cylinders"].map(CYLINDER_MAP)
    if df["cylinders"].isna().any():
        raise ValueError("The dataset contains an unsupported cylinder value.")

    df["cylinders"] = df["cylinders"].astype(int)
    df["average-mpg"] = df[["city-mpg", "highway-mpg"]].mean(axis=1)
    df["horsepower-per-1000-weight-units"] = (
        df["horsepower"] / (df["curb-weight"] / 1000)
    )
    df["engine-size-per-cylinder"] = df["engine-size"] / df["cylinders"]
    return df.drop(columns=["num-of-cylinders"])


def build_model(X_train: pd.DataFrame) -> TransformedTargetRegressor:
    numeric_features = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X_train.select_dtypes(include="object").columns.tolist()

    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
    regressor = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="rmse",
        tree_method="hist",
        random_state=42,
        n_jobs=1,
    )
    base_pipeline = Pipeline(
        [("preprocessor", preprocessor), ("regressor", regressor)]
    )
    return TransformedTargetRegressor(
        regressor=base_pipeline,
        func=np.log,
        inverse_func=np.exp,
    )


def evaluate(
    model: TransformedTargetRegressor,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, float]:
    predictions = model.predict(X)
    return {
        "MAE": mean_absolute_error(y, predictions),
        "RMSE": np.sqrt(mean_squared_error(y, predictions)),
        "R-squared": r2_score(y, predictions),
        "MAPE (%)": mean_absolute_percentage_error(y, predictions) * 100,
    }


def main() -> None:
    df = load_data()
    X = df.drop(columns="price")
    y = df["price"]
    if (y <= 0).any():
        raise ValueError("Log-target training requires all prices to be positive.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)
    parameter_grid = {
        "regressor__regressor__n_estimators": [200, 300, 400],
        "regressor__regressor__max_depth": [2, 3, 4],
        "regressor__regressor__learning_rate": [0.03, 0.05],
    }
    search = GridSearchCV(
        estimator=build_model(X_train),
        param_grid=parameter_grid,
        scoring="neg_mean_absolute_error",
        cv=cross_validation,
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )
    search.fit(X_train, y_train)

    print(f"Training rows: {len(X_train)}")
    print(f"Held-out test rows: {len(X_test)}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Best mean cross-validation MAE: {-search.best_score_:.2f}")
    metrics = pd.DataFrame(
        {
            "Training": evaluate(search.best_estimator_, X_train, y_train),
            "Test": evaluate(search.best_estimator_, X_test, y_test),
        }
    )
    print("\nModel performance:")
    print(metrics.round(3).to_string())

    final_model = search.best_estimator_
    final_model.fit(X, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump(final_model, MODEL_PATH)
    print(f"\nFinal model saved to: {MODEL_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
