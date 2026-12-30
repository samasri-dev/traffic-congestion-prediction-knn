"""
Traffic Flow Analysis and Congestion Prediction using K-Nearest Neighbors (KNN)
===============================================================================

DATASET (real, public, no API key needed)
-----------------------------------------
Metro Interstate Traffic Volume - UCI Machine Learning Repository
Hourly westbound traffic volume of Interstate 94 (I-94), station ATR 301,
between Minneapolis and St Paul, Minnesota, USA. Period: 2012 - 2018.
Page : https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
Cite : Hogue, J. (2019). Metro Interstate Traffic Volume [Dataset].
       UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B

IMPORTANT: this is a HISTORICAL dataset (previously collected sensor data).
It is NOT a live real-time feed.

HOW TO RUN:   python traffic_knn.py
"""

import io
import gzip
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save charts as files (no pop-up windows)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Settings (you can change these)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "output"
CSV_NAME = "Metro_Interstate_Traffic_Volume.csv"
DATA_URL = ("https://archive.ics.uci.edu/static/public/492/"
            "metro+interstate+traffic+volume.zip")
PAGE_URL = "https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume"

TEST_FRACTION = 0.20                      # last 20% of time is the test set
K_CANDIDATES = list(range(1, 42, 2))      # odd values 1,3,5,...,41
CLASS_ORDER = ["Low Traffic", "Moderate Traffic", "High Traffic"]
FEATURES = ["hour", "day_of_week", "month", "is_weekend", "is_holiday",
            "temp", "rain_1h", "snow_1h", "clouds_all"]


def heading(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


# ----------------------------------------------------------------------------
# STEP 1: Download / load the dataset
# ----------------------------------------------------------------------------
def read_traffic_csv(source):
    # keep_default_na=False so that the word "None" in the holiday column is
    # kept as text (it means "not a holiday"), not treated as missing data.
    return pd.read_csv(source, keep_default_na=False, na_values=[""])


def download_dataset():
    DATA_DIR.mkdir(exist_ok=True)
    local_csv = DATA_DIR / CSV_NAME
    if local_csv.exists():
        print(f"Using dataset already saved at: {local_csv}")
        return read_traffic_csv(local_csv), "local copy of the UCI file"

    print(f"Downloading dataset from UCI:\n  {DATA_URL}")
    try:
        resp = requests.get(DATA_URL, timeout=60,
                            headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            names = zf.namelist()
            target = next(n for n in names
                          if n.endswith(".csv") or n.endswith(".csv.gz"))
            raw = zf.read(target)
        if target.endswith(".gz"):
            raw = gzip.decompress(raw)
        local_csv.write_bytes(raw)
        print(f"Download complete. Saved to: {local_csv}")
        return read_traffic_csv(local_csv), "downloaded from UCI (zip)"
    except Exception as err:
        print(f"Direct download failed ({err}). Trying the 'ucimlrepo' package...")

    try:
        from ucimlrepo import fetch_ucirepo      # pip install ucimlrepo
        data = fetch_ucirepo(id=492).data
        df = pd.concat([data.features, data.targets], axis=1)
        df = df.loc[:, ~df.columns.duplicated()]
        df.to_csv(local_csv, index=False)
        print(f"Downloaded using ucimlrepo. Saved to: {local_csv}")
        return read_traffic_csv(local_csv), "downloaded from UCI (ucimlrepo)"
    except Exception as err:
        raise SystemExit(
            "\nERROR: Could not download the dataset automatically.\n"
            f"Reason: {err}\n\n"
            "What to do:\n"
            "  1. Check your internet connection and run the program again.\n"
            f"  2. Or open {PAGE_URL}\n"
            "     click 'Download', unzip it, and place the file\n"
            f"     '{CSV_NAME}' inside the folder:  {DATA_DIR}\n"
            "     Then run the program again.\n"
            "  3. Alternative source: search 'Metro Interstate Traffic Volume' "
            "on Kaggle (same data).\n"
            "No fake data has been used.")


# ----------------------------------------------------------------------------
# Main program
# ----------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")

    # ---- Step 1: load ------------------------------------------------------
    heading("STEP 1: LOAD DATASET")
    df, source_note = download_dataset()
    print(f"Data source: {source_note}")

    # ---- Step 2: look at the data -----------------------------------------
    heading("STEP 2: DATASET OVERVIEW")
    print(f"Shape (rows, columns): {df.shape}")
    print("\nColumns and data types:")
    print(df.dtypes)
    print("\nFirst 5 records:")
    print(df.head().to_string())
    print("\nStatistical summary (numeric columns):")
    print(df.describe().round(2).to_string())

    # ---- Step 3: missing values and duplicates ----------------------------
    heading("STEP 3: MISSING VALUES AND DUPLICATES")
    missing = df.isna().sum()
    print("Missing values per column:")
    print(missing.to_string())
    print(f"Total missing values: {int(missing.sum())}")
    exact_dups = int(df.duplicated().sum())
    print(f"Exact duplicate rows: {exact_dups}")
    df["date_time"] = pd.to_datetime(df["date_time"])
    time_dups = int(df.duplicated(subset="date_time").sum())
    print(f"Rows that repeat an already-seen date_time: {time_dups} "
          "(same hour recorded more than once, e.g. with several weather descriptions)")

    # ---- Step 4: cleaning ---------------------------------------------------
    heading("STEP 4: DATA CLEANING")
    n0 = len(df)
    df = df.drop_duplicates()
    print(f"Removed exact duplicate rows            : {n0 - len(df)}")

    n1 = len(df)
    df = df.drop_duplicates(subset="date_time", keep="first")
    print(f"Kept one record per hour (by date_time) : {n1 - len(df)} rows removed")

    n2 = len(df)
    df = df[df["temp"] > 0]          # 0 Kelvin is physically impossible
    print(f"Removed impossible temperature (<= 0 K) : {n2 - len(df)}")

    n3 = len(df)
    df = df[df["rain_1h"] < 500]     # >500 mm of rain in 1 hour is not realistic
    print(f"Removed impossible rainfall (>= 500 mm) : {n3 - len(df)}")

    df = df.dropna(subset=["traffic_volume"] + ["temp", "rain_1h", "snow_1h", "clouds_all"])
    df = df.sort_values("date_time").reset_index(drop=True)   # time order
    print(f"Rows remaining after cleaning           : {len(df)}")
    print(f"Time range: {df['date_time'].min()}  ->  {df['date_time'].max()}")

    # ---- Step 5: feature engineering ---------------------------------------
    heading("STEP 5: FEATURE SELECTION")
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek      # Monday = 0
    df["month"] = df["date_time"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = (df["holiday"].astype(str).str.strip().str.lower() != "none").astype(int)
    print("Input features used by KNN:")
    for f in FEATURES:
        print(f"  - {f}")
    print("NOTE: 'traffic_volume' is NOT an input feature; it is only used to")
    print("create the congestion label, so the model cannot simply read the answer.")

    # ---- Step 6: chronological split (before making labels) ----------------
    heading("STEP 6: CHRONOLOGICAL TRAIN-TEST SPLIT")
    split_at = int(len(df) * (1 - TEST_FRACTION))
    train_df = df.iloc[:split_at].copy()
    test_df = df.iloc[split_at:].copy()
    print(f"Training rows: {len(train_df)}  "
          f"({train_df['date_time'].min().date()} to {train_df['date_time'].max().date()})")
    print(f"Testing rows : {len(test_df)}  "
          f"({test_df['date_time'].min().date()} to {test_df['date_time'].max().date()})")
    print("The oldest 80% is used for training and the newest 20% for testing,")
    print("so the model never sees the future while learning.")

    # ---- Step 7: congestion labels -----------------------------------------
    heading("STEP 7: CREATING TRAFFIC CONGESTION CLASSES")
    low_cut, high_cut = train_df["traffic_volume"].quantile([1 / 3, 2 / 3])
    print("The dataset has NO official congestion label. Only vehicle counts exist.")
    print("Labels are derived from traffic_volume using the 33rd and 66th")
    print("percentiles of the TRAINING data only (so test data does not influence them):")
    print(f"  Low Traffic      : volume <= {low_cut:.0f} vehicles/hour")
    print(f"  Moderate Traffic : {low_cut:.0f} < volume <= {high_cut:.0f}")
    print(f"  High Traffic     : volume > {high_cut:.0f}")

    def to_class(v):
        if v <= low_cut:
            return CLASS_ORDER[0]
        if v <= high_cut:
            return CLASS_ORDER[1]
        return CLASS_ORDER[2]

    train_df["traffic_class"] = train_df["traffic_volume"].apply(to_class)
    test_df["traffic_class"] = test_df["traffic_volume"].apply(to_class)
    df["traffic_class"] = df["traffic_volume"].apply(to_class)

    print("\nClass counts - training set:")
    print(train_df["traffic_class"].value_counts().reindex(CLASS_ORDER).to_string())
    print("\nClass counts - test set:")
    print(test_df["traffic_class"].value_counts().reindex(CLASS_ORDER).to_string())

    X_train, y_train = train_df[FEATURES], train_df["traffic_class"]
    X_test, y_test = test_df[FEATURES], test_df["traffic_class"]

    # ---- Step 8: choose K using time-aware cross-validation ----------------
    heading("STEP 8: CHOOSING THE BEST K")
    print("Trying odd K values with 5-fold time-series cross-validation on the")
    print("TRAINING data only. Scaling is done inside each fold (no leakage).")
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = []
    for k in K_CANDIDATES:
        pipe = Pipeline([("scale", StandardScaler()),
                         ("knn", KNeighborsClassifier(n_neighbors=k))])
        score = cross_val_score(pipe, X_train, y_train, cv=tscv,
                                scoring="accuracy").mean()
        cv_scores.append(score)
        print(f"  K = {k:2d}  ->  cross-validation accuracy = {score:.4f}")
    best_k = K_CANDIDATES[int(np.argmax(cv_scores))]
    print(f"\nSelected K = {best_k} (highest cross-validation accuracy).")
    print("Odd K values are used so that majority voting among 3 classes has fewer ties.")

    # ---- Step 9: scaling + training ----------------------------------------
    heading("STEP 9: FEATURE SCALING AND KNN TRAINING")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # learn mean/std from train only
    X_test_scaled = scaler.transform(X_test)         # apply the same to test
    print("StandardScaler fitted on training data only; same scaling applied to test data.")
    knn = KNeighborsClassifier(n_neighbors=best_k)
    knn.fit(X_train_scaled, y_train)
    print(f"KNN classifier trained with K = {best_k} (Euclidean distance).")

    # ---- Step 10: predictions ----------------------------------------------
    heading("STEP 10: PREDICTIONS ON THE TEST DATA")
    y_pred = knn.predict(X_test_scaled)
    results = test_df[["date_time"] + FEATURES + ["traffic_volume"]].copy()
    results["actual_class"] = y_test.values
    results["predicted_class"] = y_pred
    results["correct"] = results["actual_class"] == results["predicted_class"]
    print("First 15 test observations (actual vs predicted):")
    print(results[["date_time", "traffic_volume", "actual_class",
                   "predicted_class", "correct"]].head(15).to_string(index=False))

    # ---- Step 11: evaluation -----------------------------------------------
    heading("STEP 11: MODEL EVALUATION")
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0)
    majority_class = y_train.value_counts().idxmax()
    baseline = float((y_test == majority_class).mean())
    print(f"Accuracy            : {acc:.4f}")
    print(f"Precision (macro)   : {prec:.4f}")
    print(f"Recall (macro)      : {rec:.4f}")
    print(f"F1-score (macro)    : {f1:.4f}")
    print(f"Baseline accuracy (always predicting '{majority_class}'): {baseline:.4f}")
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    cm_df = pd.DataFrame(cm, index=[f"Actual {c}" for c in CLASS_ORDER],
                         columns=[f"Pred {c}" for c in CLASS_ORDER])
    print("\nConfusion matrix:")
    print(cm_df.to_string())
    report = classification_report(y_test, y_pred, labels=CLASS_ORDER,
                                   digits=4, zero_division=0)
    print("\nClassification report:")
    print(report)

    # ---- Step 12: charts ---------------------------------------------------
    heading("STEP 12: CREATING CHARTS")
    colors = {"Low Traffic": "#4CAF50", "Moderate Traffic": "#FFC107",
              "High Traffic": "#F44336"}

    # 1. Traffic volume distribution
    plt.figure(figsize=(8, 5))
    plt.hist(df["traffic_volume"], bins=40, color="#3F51B5", edgecolor="white")
    plt.axvline(low_cut, color="green", linestyle="--", label=f"Low/Moderate cut = {low_cut:.0f}")
    plt.axvline(high_cut, color="red", linestyle="--", label=f"Moderate/High cut = {high_cut:.0f}")
    plt.title("Distribution of Hourly Traffic Volume (I-94)")
    plt.xlabel("Vehicles per hour"); plt.ylabel("Number of hours"); plt.legend()
    plt.tight_layout(); plt.savefig(OUT_DIR / "01_traffic_volume_distribution.png", dpi=150); plt.close()

    # 2. Class distribution (train vs test)
    counts = pd.DataFrame({
        "Training": train_df["traffic_class"].value_counts().reindex(CLASS_ORDER),
        "Testing": test_df["traffic_class"].value_counts().reindex(CLASS_ORDER)})
    counts.plot(kind="bar", figsize=(8, 5), color=["#3F51B5", "#FF9800"])
    plt.title("Traffic Class Distribution (Training vs Testing)")
    plt.xlabel("Traffic class"); plt.ylabel("Number of hours"); plt.xticks(rotation=0)
    plt.tight_layout(); plt.savefig(OUT_DIR / "02_class_distribution.png", dpi=150); plt.close()

    # 3. Monthly average traffic over time
    monthly = df.set_index("date_time")["traffic_volume"].resample("MS").mean()
    plt.figure(figsize=(11, 5))
    plt.plot(monthly.index, monthly.values, color="#3F51B5", marker="o", markersize=3)
    plt.title("Average Hourly Traffic Volume per Month")
    plt.xlabel("Date"); plt.ylabel("Average vehicles per hour")
    plt.tight_layout(); plt.savefig(OUT_DIR / "03_monthly_traffic_trend.png", dpi=150); plt.close()

    # 4. Average traffic by hour (weekday vs weekend)
    hourly = df.groupby(["hour", "is_weekend"])["traffic_volume"].mean().unstack()
    plt.figure(figsize=(9, 5))
    plt.plot(hourly.index, hourly[0], marker="o", label="Weekday", color="#3F51B5")
    plt.plot(hourly.index, hourly[1], marker="s", label="Weekend", color="#FF9800")
    plt.title("Average Traffic Volume by Hour of the Day")
    plt.xlabel("Hour of day (0-23)"); plt.ylabel("Average vehicles per hour")
    plt.xticks(range(0, 24, 2)); plt.legend()
    plt.tight_layout(); plt.savefig(OUT_DIR / "04_traffic_by_hour.png", dpi=150); plt.close()

    # 5. K vs accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(K_CANDIDATES, cv_scores, marker="o", color="#3F51B5")
    plt.axvline(best_k, color="red", linestyle="--", label=f"Selected K = {best_k}")
    plt.title("Choosing K: Cross-Validation Accuracy"); plt.xlabel("K (number of neighbours)")
    plt.ylabel("Cross-validation accuracy"); plt.legend()
    plt.tight_layout(); plt.savefig(OUT_DIR / "05_k_vs_accuracy.png", dpi=150); plt.close()

    # 6. Confusion matrix
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER)
    plt.title(f"Confusion Matrix (KNN, K = {best_k})")
    plt.xlabel("Predicted class"); plt.ylabel("Actual class")
    plt.tight_layout(); plt.savefig(OUT_DIR / "06_confusion_matrix.png", dpi=150); plt.close()

    # 7. Actual vs predicted counts
    ap = pd.DataFrame({"Actual": y_test.value_counts().reindex(CLASS_ORDER),
                       "Predicted": pd.Series(y_pred).value_counts().reindex(CLASS_ORDER).fillna(0)})
    ap.plot(kind="bar", figsize=(8, 5), color=["#3F51B5", "#FF9800"])
    plt.title("Actual vs Predicted Traffic Classes (Test Data)")
    plt.xlabel("Traffic class"); plt.ylabel("Number of hours"); plt.xticks(rotation=0)
    plt.tight_layout(); plt.savefig(OUT_DIR / "07_actual_vs_predicted_counts.png", dpi=150); plt.close()

    # 8. Actual vs predicted over the first 7 days of the test period
    level = {c: i for i, c in enumerate(CLASS_ORDER)}
    sample = results.head(24 * 7)
    plt.figure(figsize=(12, 5))
    plt.step(sample["date_time"], sample["actual_class"].map(level), where="mid",
             label="Actual", color="#3F51B5", linewidth=2)
    plt.step(sample["date_time"], sample["predicted_class"].map(level), where="mid",
             label="Predicted", color="#F44336", linestyle="--", linewidth=1.5)
    plt.yticks(range(3), CLASS_ORDER)
    plt.title("Actual vs Predicted Traffic Class (first 7 days of the test period)")
    plt.xlabel("Date and time"); plt.legend(); plt.xticks(rotation=20)
    plt.tight_layout(); plt.savefig(OUT_DIR / "08_actual_vs_predicted_timeline.png", dpi=150); plt.close()
    print("Saved 8 charts in the output folder.")

    # ---- Step 13: save files -----------------------------------------------
    heading("STEP 13: SAVING RESULTS")
    df.to_csv(OUT_DIR / "cleaned_data.csv", index=False)
    results.to_csv(OUT_DIR / "prediction_results.csv", index=False)
    with open(OUT_DIR / "evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write("Traffic Congestion Prediction using KNN - Evaluation Report\n")
        f.write(f"Dataset: UCI Metro Interstate Traffic Volume ({PAGE_URL})\n")
        f.write("Type of data: historical (2012-2018), NOT live real-time data\n")
        f.write(f"Rows after cleaning: {len(df)} | Train: {len(train_df)} | Test: {len(test_df)}\n")
        f.write(f"Thresholds (training percentiles): Low <= {low_cut:.0f}, "
                f"Moderate <= {high_cut:.0f}, High > {high_cut:.0f}\n")
        f.write(f"Selected K: {best_k}\n\n")
        f.write(f"Accuracy          : {acc:.4f}\n")
        f.write(f"Precision (macro) : {prec:.4f}\n")
        f.write(f"Recall (macro)    : {rec:.4f}\n")
        f.write(f"F1-score (macro)  : {f1:.4f}\n")
        f.write(f"Baseline accuracy : {baseline:.4f}\n\n")
        f.write("Confusion matrix:\n" + cm_df.to_string() + "\n\n")
        f.write("Classification report:\n" + report)
    print(f"Saved: cleaned_data.csv, prediction_results.csv, evaluation_report.txt")
    print(f"All files are inside: {OUT_DIR}")
    heading("PROGRAM FINISHED SUCCESSFULLY")


if __name__ == "__main__":
    main()
