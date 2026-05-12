from src.data_preprocessing import load_data
from src.feature_engineering import create_features
from src.train_model import train_model
from src.predict import make_submission


def main():
    print("Loading data...")
    train, test = load_data()

    print("Creating features...")
    X_train, y_train, X_test = create_features(train, test)

    print("Training model...")
    model = train_model(X_train, y_train)

    print("Generating predictions...")
    make_submission(model, X_test, test)

    print("Done!")


if __name__ == "__main__":
    main()