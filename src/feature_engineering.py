import pandas as pd


def add_date_features(df):
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    return df


def encode_categories(train, test):
    for col in ["family"]:
        all_vals = pd.concat([train[col], test[col]], axis=0)
        mapping = {v: i for i, v in enumerate(all_vals.astype(str).unique())}
        train[col] = train[col].astype(str).map(mapping)
        test[col] = test[col].astype(str).map(mapping)
    return train, test


def create_features(train, test):
    train = add_date_features(train)
    test = add_date_features(test)

    train, test = encode_categories(train, test)

    features = [
        "store_nbr",
        "family",
        "onpromotion",
        "year",
        "month",
        "day",
        "dayofweek",
    ]

    X_train = train[features]
    y_train = train["sales"]
    X_test = test[features]

    return X_train, y_train, X_test