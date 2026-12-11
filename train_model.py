from pathlib import Path
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

BASE_DIR = Path(__file__).resolve().parent

CROP_DICT = {
    1: "rice",
    2: "maize",
    3: "jute",
    4: "cotton",
    5: "coconut",
    6: "papaya",
    7: "orange",
    8: "apple",
    9: "muskmelon",
    10: "watermelon",
    11: "grapes",
    12: "mango",
    13: "banana",
    14: "pomegranate",
    15: "lentil",
    16: "blackgram",
    17: "mungbean",
    18: "mothbeans",
    19: "pigeonpeas",
    20: "kidneybeans",
    21: "chickpea",
    22: "coffee",
}

LABEL_TO_ID = {name: crop_id for crop_id, name in CROP_DICT.items()}
FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def train_and_save() -> float:
    df = pd.read_csv(BASE_DIR / "crop.csv")
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df["label"].map(LABEL_TO_ID).to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mx = MinMaxScaler()
    X_train_mx = mx.fit_transform(X_train)
    X_test_mx = mx.transform(X_test)

    sc = StandardScaler()
    X_train_sc = sc.fit_transform(X_train_mx)
    X_test_sc = sc.transform(X_test_mx)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)
    test_acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {test_acc:.4f}")

    # Refit on full dataset for production deployment artifacts
    mx_full = MinMaxScaler()
    X_full_mx = mx_full.fit_transform(X)

    sc_full = StandardScaler()
    X_full_sc = sc_full.fit_transform(X_full_mx)

    model_full = RandomForestClassifier(n_estimators=100, random_state=42)
    model_full.fit(X_full_sc, y)

    with (BASE_DIR / "minmaxscaler1.pkl").open("wb") as f:
        pickle.dump(mx_full, f)
    with (BASE_DIR / "standscaler1.pkl").open("wb") as f:
        pickle.dump(sc_full, f)
    with (BASE_DIR / "model11.pkl").open("wb") as f:
        pickle.dump(model_full, f)

    print("Saved minmaxscaler1.pkl, standscaler1.pkl, and model11.pkl successfully.")
    return test_acc


if __name__ == "__main__":
    train_and_save()
