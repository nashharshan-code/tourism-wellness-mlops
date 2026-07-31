"""
Model building, tuning, and registration for the Wellness Tourism
Package purchase-prediction model.

- Loads the train/test data from the Hugging Face dataset space.
- Builds a preprocessing + XGBoost pipeline.
- Tunes hyperparameters with GridSearchCV.
- Logs all tuned parameters and metrics to MLflow.
- Evaluates the best model on the held-out test set.
- Registers the best model on the Hugging Face model hub.

Requires the environment variable HF_TOKEN to be set. Optionally set
MLFLOW_TRACKING_URI to point at a running MLflow server (defaults to a
local ./mlruns file store).
"""

import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from huggingface_hub import HfApi, create_repo, hf_hub_download
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

# TODO: replace with your own Hugging Face username/org
HF_USERNAME = "Nashharshan"
DATASET_REPO_ID = f"{HF_USERNAME}/tourism-wellness-dataset"
MODEL_REPO_ID = f"{HF_USERNAME}/tourism-wellness-model"

HF_TOKEN = os.environ.get("HF_TOKEN")
api = HfApi(token=HF_TOKEN)

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("tourism-wellness-package")

TARGET = "ProdTaken"
CATEGORICAL_COLS = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation",
]
NUMERIC_COLS = [
    "Age",
    "CityTier",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome",
]

# ---------------------------------------------------------------------
# 1. Load the train/test data from the Hugging Face dataset space
# ---------------------------------------------------------------------
train_path = hf_hub_download(
    repo_id=DATASET_REPO_ID, filename="train.csv", repo_type="dataset", token=HF_TOKEN
)
test_path = hf_hub_download(
    repo_id=DATASET_REPO_ID, filename="test.csv", repo_type="dataset", token=HF_TOKEN
)
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train, y_train = train_df[CATEGORICAL_COLS + NUMERIC_COLS], train_df[TARGET]
X_test, y_test = test_df[CATEGORICAL_COLS + NUMERIC_COLS], test_df[TARGET]

# ---------------------------------------------------------------------
# 2. Define the preprocessing + model pipeline and the parameter grid
# ---------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            SimpleImputer(strategy="median"),
            NUMERIC_COLS,
        ),
        (
            "cat",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            CATEGORICAL_COLS,
        ),
    ]
)

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            XGBClassifier(
                eval_metric="logloss",
                random_state=42,
                scale_pos_weight=scale_pos_weight,
            ),
        ),
    ]
)

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [3, 5, 7],
    "model__learning_rate": [0.05, 0.1],
}

# ---------------------------------------------------------------------
# 3. Tune the model and log everything to MLflow
# ---------------------------------------------------------------------
with mlflow.start_run(run_name="xgboost-gridsearch") as run:
    grid_search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=5,
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    mlflow.log_params(grid_search.best_params_)

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    mlflow.log_metrics(metrics)
    mlflow.sklearn.log_model(
        best_model, artifact_path="model", serialization_format="pickle"
    )

    print("Best params:", grid_search.best_params_)
    print("Test metrics:", metrics)

# ---------------------------------------------------------------------
# 4. Save the best model locally and register it on the HF model hub
# ---------------------------------------------------------------------
os.makedirs("tourism_project/model_building", exist_ok=True)
model_path = "tourism_project/model_building/best_model.joblib"
joblib.dump(best_model, model_path)

create_repo(
    repo_id=MODEL_REPO_ID,
    repo_type="model",
    private=False,
    exist_ok=True,
    token=HF_TOKEN,
)
api.upload_file(
    path_or_fileobj=model_path,
    path_in_repo="best_model.joblib",
    repo_id=MODEL_REPO_ID,
    repo_type="model",
    token=HF_TOKEN,
)
print(f"Best model registered at https://huggingface.co/{MODEL_REPO_ID}")
