import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression

from src.config import FEATURE_K, TEST_END, TEST_START, TRAIN_END, VAL_END, VAL_START


def load_dataset(path):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index()


def split_dataset(df):
    train = df[:TRAIN_END]
    val = df[VAL_START:VAL_END]
    test = df[TEST_START:TEST_END]
    return train, val, test


def prepare_tabular_data(df, k=FEATURE_K):
    train, val, test = split_dataset(df)

    X_train = train.drop(columns="target")
    y_train = train["target"]

    X_val = val.drop(columns="target")
    y_val = val["target"]

    X_test = test.drop(columns="target")
    y_test = test["target"]

    selector = SelectKBest(score_func=f_regression, k=min(k, X_train.shape[1]))
    selector.fit(X_train, y_train)
    selected_features = X_train.columns[selector.get_support()].tolist()

    X_train = X_train[selected_features].copy()
    X_val = X_val[selected_features].copy()
    X_test = X_test[selected_features].copy()

    return {
        "df": df,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "selected_features": selected_features,
    }
