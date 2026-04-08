from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def build_model(model_type):
    name = model_type.lower()

    if name == "ridge":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=0.1)),
        ])

    if name == "svr":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR(C=0.1, epsilon=0.001, kernel="rbf")),
        ])

    if name in {"randomforest", "random_forest", "rf"}:
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )

    raise ValueError(f"Unsupported model type: {model_type}")


def list_models():
    return ["ridge", "svr", "random_forest", "xgboost", "lstm"]
