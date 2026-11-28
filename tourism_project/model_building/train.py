
# Model training script

import pandas as pd
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.metrics import classification_report

X_train = pd.read_csv("tourism_project/data/X_train.csv")
X_test = pd.read_csv("tourism_project/data/X_test.csv")
y_train = pd.read_csv("tourism_project/data/y_train.csv").squeeze()
y_test = pd.read_csv("tourism_project/data/y_test.csv").squeeze()

class_weight = y_train.value_counts()[0] / y_train.value_counts()[1]
xgb_model = xgb.XGBClassifier(eval_metric='logloss', random_state=42, scale_pos_weight=class_weight)

# Let's create a pipeline which includes preprocessing
categorical_features = X_train.select_dtypes(include=['object']).columns.tolist()
numerical_features = X_train.select_dtypes(include=['int64', 'float64']).columns

preprocessor = make_column_transformer(
    (OneHotEncoder(handle_unknown='ignore'), categorical_features),
    (StandardScaler(), numerical_features)
)

mlpipeline = make_pipeline(preprocessor, xgb_model)

# Define hyperparameter grid for tuning
param_grid = {
    'xgbclassifier__n_estimators': [100, 200],
    'xgbclassifier__max_depth': [3, 5],
    'xgbclassifier__learning_rate': [0.01, 0.1]
}

# Use GridSearchCV for hyperparameter tuning
grid_search = GridSearchCV(mlpipeline, param_grid, cv=3, scoring='f1', n_jobs=-1)
grid_search.fit(X_train, y_train)

# Log all the parameters and metrics to MLflow
import mlflow

try:
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment("Tourist_Package_Prediction")
except Exception:
    mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Tourist_Package_Prediction")
with mlflow.start_run():
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(nested=True):
            mlflow.log_params(results["params"][i])
            mlflow.log_metric("mean_cv_score", results["mean_test_score"][i])

    # Log best hyperparameters
    mlflow.log_params(grid_search.best_params_)

    # Evaluate best model on unseen test set
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    print("Test Classification Report:\n", classification_report(y_test, y_pred))

    report = classification_report(y_test, y_pred, output_dict=True)
    mlflow.log_metrics({
        "test_accuracy": report["accuracy"],
        "test_precision": report["1"]["precision"],
        "test_recall": report["1"]["recall"],
        "test_f1": report["1"]["f1-score"],
    })

# Save the best model
import joblib
import os
os.makedirs("tourism_project/deployment", exist_ok=True)
joblib.dump(grid_search.best_estimator_, "tourism_project/deployment/best_model.pkl")
