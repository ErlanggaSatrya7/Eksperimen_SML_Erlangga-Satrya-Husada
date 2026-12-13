"""Otomatisasi preprocessing dataset Heart Disease.

Langkah sama persis dengan notebook Eksperimen_Erlangga-Satrya-Husada.ipynb:
1. Load data  2. Hapus duplikat & missing value  3. Winsorizing outlier (IQR)
4. Train/test split (stratified)  5. StandardScaler (fit hanya di train)
"""
import argparse
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "target"
NUM_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    for col in NUM_COLS:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return df


def preprocess(raw_path: str, output_dir: str, test_size: float = 0.2, seed: int = 42):
    """Return X_train, X_test, y_train, y_test (siap dilatih) dan simpan ke CSV."""
    df = clean_data(load_data(raw_path))
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train, X_test = X_train.copy(), X_test.copy()
    X_train[NUM_COLS] = scaler.fit_transform(X_train[NUM_COLS])
    X_test[NUM_COLS] = scaler.transform(X_test[NUM_COLS])

    os.makedirs(output_dir, exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(os.path.join(output_dir, "heart_train.csv"), index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(os.path.join(output_dir, "heart_test.csv"), index=False)
    joblib.dump(scaler, os.path.join(output_dir, "scaler.joblib"))
    print(f"Selesai. Train={X_train.shape}, Test={X_test.shape} -> {output_dir}")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=os.path.join(here, "..", "heart_raw", "heart.csv"))
    p.add_argument("--out", default=os.path.join(here, "heart_preprocessing"))
    a = p.parse_args()
    preprocess(a.raw, a.out)
