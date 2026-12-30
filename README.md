# Traffic Flow Analysis and Congestion Prediction using KNN

A Machine Learning project. One command downloads a real public
traffic dataset, cleans it, trains a K-Nearest Neighbors (KNN) classifier, and saves
the metrics, charts and predictions.

## About the dataset
- Name: **Metro Interstate Traffic Volume** (UCI Machine Learning Repository)
- Content: hourly traffic volume of westbound Interstate 94 (station ATR 301, between
  Minneapolis and St Paul, USA), with weather and holiday information, 2012-2018.
- Page: https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
- DOI: https://doi.org/10.24432/C5X60B  (Hogue, J., 2019)
- No API key and no registration are needed.
- This is **historical** data (previously recorded by a road sensor). It is **not live
  real-time data**.
- The dataset has **no official congestion label**. The program creates
  Low / Moderate / High classes from the vehicle count using percentiles of the training data.

## Results
Test accuracy: **83.48%** (baseline 33.49%), K = 17, on 8,113 unseen hours.

![Traffic by hour](images/traffic_by_hour.png)
![Confusion matrix](images/confusion_matrix.png)

## What you need
- Python 3.9 or newer (https://www.python.org/downloads/)
- An internet connection (only for the first run, to download the dataset)

## Step-by-step instructions
1. Unzip the project folder and open a terminal (Command Prompt on Windows) inside it.
2. (Recommended) Create a virtual environment:
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv venv` then `source venv/bin/activate`
3. Install the libraries: `pip install -r requirements.txt`
4. Run the program: `python traffic_knn.py`
   (Mac/Linux may need `python3 traffic_knn.py`)
5. Wait 1-3 minutes. The screen prints every step: dataset overview, missing values,
   duplicates, cleaning, labels, choice of K, predictions and evaluation metrics.
6. Open the `output` folder to see all results.

## Files created
| Location | File | Meaning |
|---|---|---|
| data/ | Metro_Interstate_Traffic_Volume.csv | Downloaded original dataset |
| output/ | cleaned_data.csv | Dataset after cleaning, with new features and labels |
| output/ | prediction_results.csv | Actual vs predicted class for every test hour |
| output/ | evaluation_report.txt | Accuracy, precision, recall, F1, confusion matrix, K, thresholds |
| output/ | 01 to 08 `.png` files | Charts (distribution, trends, K selection, confusion matrix, actual vs predicted) |

## How the program works (short)
1. Download and load data with Pandas.
2. Show shape, columns, sample rows, missing values, duplicates.
3. Clean: remove duplicate rows, keep one record per hour, remove impossible values
   (temperature 0 K, rainfall of 500 mm or more in one hour).
4. Create features: hour, day of week, month, weekend, holiday, temperature, rain, snow, cloud cover.
5. Split by time: oldest 80% for training, newest 20% for testing (no future data leaks into training).
6. Create the 3 traffic classes from training-data percentiles (33rd and 66th).
7. Choose K (odd values 1 to 41) with time-series cross-validation on the training data.
8. Scale features (StandardScaler, fitted on training data only) and train KNN.
9. Predict the test data, then compute accuracy, macro precision, recall, F1,
   confusion matrix and classification report. A "always predict the most common class"
   baseline is also printed for comparison.
10. Save charts and CSV files.

## Troubleshooting
- **Download failed**: the program prints a clear message. Download the dataset manually from the
  UCI page above, unzip it, and put `Metro_Interstate_Traffic_Volume.csv` inside the `data` folder
  (if the file is `.csv.gz`, extract it first). Run the program again. The same data is also on Kaggle.
- **ModuleNotFoundError**: run `pip install -r requirements.txt` again.
- **`python` not found**: try `python3`.
- Nothing is ever replaced with fake data. If the data cannot be loaded, the program stops.

