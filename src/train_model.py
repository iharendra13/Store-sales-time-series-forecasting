# from sklearn.ensemble import RandomForestRegressor
# import joblib
# import os


# def train_model(X_train, y_train):
#     model = RandomForestRegressor(
#         n_estimators=50,
#         random_state=42,
#         n_jobs=-1,
#     )
#     model.fit(X_train, y_train)

#     os.makedirs("models", exist_ok=True)
#     joblib.dump(model, "models/sales_model.pkl")

#     return model

from sklearn.linear_model import LinearRegression
import joblib
import os


def train_model(X_train, y_train):
    print("Using Linear Regression model...")

    model = LinearRegression()
    model.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/sales_model.pkl")

    print("Model saved to models/sales_model.pkl")
    return model