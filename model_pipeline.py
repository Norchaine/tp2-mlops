import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def prepare_data(filename="default of credit card clients.csv"):
    df = pd.read_csv(filename, header=1)

    df = df.dropna()
    df = df.drop_duplicates()

    X = df.drop("default payment next month", axis=1)
    y = df["default payment next month"]

    X = X.drop("ID", axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, X_train_sc, X_test_sc


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=3,
        min_samples_split=2,
        bootstrap=True,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("Rapport de classification :")
    print(classification_report(y_test, y_pred))

    return y_pred


def save_model(model, filename="random_forest_model.pkl"):
    joblib.dump(model, filename)
    print("Modèle sauvegardé :", filename)


def load_model(filename="random_forest_model.pkl"):
    model = joblib.load(filename)
    print("Modèle chargé :", filename)
    return model
