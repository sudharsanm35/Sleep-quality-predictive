"""
generate_dataset.py
--------------------
Generates a realistic synthetic dataset for the Sleep Quality Predictor
project, matching the feature list from the project brief:
    - Sleep Duration (hours)
    - Bedtime / Wake-up time
    - Caffeine Intake (None/Low/Moderate/High)
    - Exercise Duration (minutes)
    - Screen Time Before Bed (minutes)
    - Stress Level (0-10)
    - Mood Before Sleep (Happy/Neutral/Sad/Anxious)
    - Sleep Interruptions (Yes/No)

Target label: Sleep Quality -> Good / Average / Poor

NOTE: The project brief references the Kaggle "Sleep Health and Lifestyle
Dataset" and the UCI "Sleep Efficiency Dataset". Those require an internet/
Kaggle-API download which isn't available in this environment, so this
script generates a rule-based synthetic dataset with realistic noise. It
is fully compatible with train.py and can be swapped out for the real
Kaggle/UCI CSV later (see README.md for column-mapping instructions).
"""

import numpy as np
import pandas as pd
import os

RANDOM_SEED = 42
N_SAMPLES = 3000

np.random.seed(RANDOM_SEED)


def generate_dataset(n_samples=N_SAMPLES):
    # ---- Raw feature generation -------------------------------------------------
    sleep_duration = np.clip(np.random.normal(6.7, 1.3, n_samples), 3.0, 10.0)

    bed_hour = np.clip(np.random.normal(23.3, 1.4, n_samples), 20.0, 26.0) % 24
    wake_hour = (bed_hour + sleep_duration) % 24

    caffeine_intake = np.random.choice(
        ["None", "Low", "Moderate", "High"], size=n_samples, p=[0.30, 0.30, 0.25, 0.15]
    )
    caffeine_map = {"None": 0, "Low": 1, "Moderate": 2, "High": 3}
    caffeine_score = np.array([caffeine_map[c] for c in caffeine_intake])

    exercise_duration = np.clip(np.random.gamma(2.0, 15.0, n_samples), 0, 120)

    screen_time = np.clip(np.random.gamma(3.0, 30.0, n_samples), 0, 240)

    stress_level = np.clip(np.random.normal(5.0, 2.2, n_samples), 0, 10).round().astype(int)

    mood = np.random.choice(
        ["Happy", "Neutral", "Sad", "Anxious"], size=n_samples, p=[0.35, 0.35, 0.15, 0.15]
    )
    mood_map = {"Happy": 0, "Neutral": 1, "Sad": 2, "Anxious": 3}
    mood_score = np.array([mood_map[m] for m in mood])

    interruptions = np.random.choice(["No", "Yes"], size=n_samples, p=[0.6, 0.4])
    interruption_score = np.array([1 if x == "Yes" else 0 for x in interruptions])

    # ---- Rule-based latent "sleep score" (higher = better sleep) ----------------
    score = (
        (sleep_duration - 6.0) * 12.0
        - (stress_level - 5.0) * 4.5
        - caffeine_score * 5.0
        - (screen_time / 60.0) * 6.0
        + (exercise_duration / 30.0) * 5.0
        - mood_score * 4.0
        - interruption_score * 10.0
    )

    # add noise to make the classification problem realistic (not trivially separable)
    score += np.random.normal(0, 8.0, n_samples)

    # ---- Convert score into 3 classes using quantile-based thresholds -----------
    q1, q2 = np.percentile(score, [33.3, 66.6])
    sleep_quality = np.where(score <= q1, "Poor", np.where(score <= q2, "Average", "Good"))

    df = pd.DataFrame(
        {
            "sleep_duration_hours": sleep_duration.round(2),
            "bedtime_hour": bed_hour.round(2),
            "wakeup_hour": wake_hour.round(2),
            "caffeine_intake": caffeine_intake,
            "exercise_duration_min": exercise_duration.round(1),
            "screen_time_min": screen_time.round(1),
            "stress_level": stress_level,
            "mood_before_sleep": mood,
            "sleep_interruptions": interruptions,
            "sleep_quality": sleep_quality,
        }
    )

    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "sleep_data.csv")
    df.to_csv(out_path, index=False)
    # NOTE: "None" is a valid caffeine_intake category (not a null value).
    # Always read this CSV back with keep_default_na=False, na_values=[]
    # (see train.py) so pandas doesn't silently convert it to NaN.
    print(f"Generated {len(df)} rows -> {out_path}")
    print("\nClass balance:")
    print(df["sleep_quality"].value_counts())
