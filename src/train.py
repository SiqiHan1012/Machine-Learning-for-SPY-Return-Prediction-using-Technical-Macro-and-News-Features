from src.backtest import evaluate_predictions
from src.data import prepare_tabular_data
from src.lstm import LSTMRunner
from src.models import build_model


def run_experiment(df, model_type):
    bundle = prepare_tabular_data(df)
    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    X_val = bundle["X_val"]
    y_val = bundle["y_val"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]

    name = model_type.lower()

    if name == "lstm":
        runner = LSTMRunner()
        runner.fit(X_train, y_train, X_val, y_val)
        pred = runner.predict(X_test)
        eval_index = X_test.index[runner.lookback:]
        y_eval = y_test.loc[eval_index]
        ret_1 = df.loc[eval_index, "ret_1"]
        metrics = evaluate_predictions(y_eval, pred, ret_1)
        return {
            "model": model_type,
            "selected_features": bundle["selected_features"],
            "pred": pred,
            "index": eval_index,
            **metrics,
        }

    model = build_model(model_type)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    ret_1 = df.loc[X_test.index, "ret_1"]
    metrics = evaluate_predictions(y_test, pred, ret_1)
    return {
        "model": model_type,
        "selected_features": bundle["selected_features"],
        "pred": pred,
        "index": X_test.index,
        **metrics,
    }
