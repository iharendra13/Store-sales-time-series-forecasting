import pandas as pd
import os


def make_submission(model, X_test, test):
    predictions = model.predict(X_test)
    predictions = predictions.clip(min=0)

    submission = pd.DataFrame({
        "id": test["id"],
        "sales": predictions,
    })

    os.makedirs("outputs", exist_ok=True)
    submission.to_csv("outputs/submission.csv", index=False)

    print("Submission saved to outputs/submission.csv")