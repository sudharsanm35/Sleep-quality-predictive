# Sleep Quality Predictor

A Machine Learning-based Sleep Quality Predictor that classifies sleep as
**Good / Average / Poor** based on lifestyle and behavioral inputs (sleep
duration, bedtime/wake-up, caffeine intake, exercise, screen time, stress,
mood, interruptions), and gives personalized tips.

## Project structure

```
sleep_quality_predictor/
├── generate_dataset.py   # creates data/sleep_data.csv
├── train.py               # trains 4 models, saves the best one + plots
├── gui_app.py              # Tkinter desktop app for live predictions
├── requirements.txt
├── data/
│   └── sleep_data.csv      # generated on first run
├── models/                 # created by train.py
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   └── meta.json
└── outputs/
    ├── confusion_matrix.png
    └── model_comparison.png
```

## Setup (Windows / VS Code / PowerShell)

1. Open this folder in VS Code (`File > Open Folder...`).
2. Open a PowerShell terminal in VS Code (`` Ctrl+` ``).
3. (Recommended) create a virtual environment:
   ```powershell
   python -m venv venv
   venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks the activation script, run once as admin:
   `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
4. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Run it

```powershell
# 1. Train the models (also auto-generates the dataset the first time)
python train.py

# 2. Launch the GUI
python gui_app.py
```

`train.py` prints accuracy and a classification report for all four models
(Logistic Regression, Random Forest, Decision Tree, SVM), saves the
best-performing one to `models/`, and writes two charts to `outputs/`:
a confusion matrix and a model-accuracy comparison bar chart.

`gui_app.py` loads the saved model and gives you a live prediction with
tips, plus a session history table.

## About the dataset

The brief references the Kaggle "Sleep Health and Lifestyle Dataset" and
the UCI "Sleep Efficiency Dataset." Downloading those requires a Kaggle API
key / internet access, so `generate_dataset.py` instead builds a realistic
**synthetic** dataset (3,000 rows) using rule-based logic + noise, so the
whole pipeline runs standalone with no external downloads.

**To swap in the real Kaggle/UCI data later:** replace `data/sleep_data.csv`
with your downloaded CSV, keeping these exact column names (rename your
columns to match, or edit the `feature_cols` list in `train.py`):

| Column | Type |
|---|---|
| `sleep_duration_hours` | float |
| `bedtime_hour` | float (e.g. 23.5 = 11:30 PM) |
| `wakeup_hour` | float |
| `caffeine_intake` | one of: None / Low / Moderate / High |
| `exercise_duration_min` | float |
| `screen_time_min` | float |
| `stress_level` | int 0-10 |
| `mood_before_sleep` | one of: Happy / Neutral / Sad / Anxious |
| `sleep_interruptions` | Yes / No |
| `sleep_quality` | target: Good / Average / Poor |

Then just re-run `python train.py`.

## Notes / gotchas already fixed

- The CSV is read with `keep_default_na=False, na_values=[]` because pandas
  would otherwise treat the literal caffeine category `"None"` as a missing
  value (NaN), which crashes model training. Already handled in `train.py`.
- Tkinter ships with the standard Windows Python installer, so no extra
  install is needed for the GUI.
