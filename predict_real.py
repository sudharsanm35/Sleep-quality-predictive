"""
Sleep Quality Predictor - Prediction Tool (LIFESTYLE-ONLY MODEL)
--------------------------------------------------------------------
Loads the model trained on lifestyle factors only (sleep duration,
exercise, stress, screen time, caffeine, mood, interruptions) —
matching the original UI mockup. Physiological fields (heart rate,
daily steps, blood pressure, etc.) were deliberately excluded; see
train_model_real.py for why.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import joblib

model = joblib.load("best_model_real.pkl")
scaler = joblib.load("scaler_real.pkl")
le = joblib.load("label_encoder_real.pkl")
feature_names = joblib.load("feature_names_real.pkl")


def _build_feature_row(user_input: dict) -> pd.DataFrame:
    row = pd.DataFrame([{
        "Sleep Duration": user_input["sleep_duration_hours"],
        "Physical Activity Level": user_input["exercise_minutes"],
        "Stress Level": user_input["stress_level"],
        "screen_time_minutes_est": user_input["screen_time_minutes"],
        "caffeine_intake_est": user_input["caffeine_intake"],
        "mood_before_sleep_est": user_input["mood_before_sleep"],
        "sleep_interruptions_est": user_input["sleep_interruptions"],
    }])
    row_encoded = pd.get_dummies(
        row, columns=["caffeine_intake_est", "mood_before_sleep_est", "sleep_interruptions_est"]
    )
    row_encoded = row_encoded.reindex(columns=feature_names, fill_value=0)
    return row_encoded


def _generate_tips(user_input: dict, prediction: str) -> list:
    tips = []
    if user_input["screen_time_minutes"] > 30:
        tips.append("Try reducing screen time by 30 minutes before bed.")
    if user_input["exercise_minutes"] < 30:
        tips.append("Increase your physical activity for better sleep.")
    if user_input["stress_level"] >= 7:
        tips.append("Consider a short wind-down routine to lower stress before bed.")
    if user_input["caffeine_intake"] in ("Moderate", "High"):
        tips.append("Cut back on caffeine, especially later in the day.")
    if user_input["sleep_duration_hours"] < 7:
        tips.append("Aim for at least 7 hours of sleep for better recovery.")
    if user_input["sleep_interruptions"] == "Yes":
        tips.append("Check your sleep environment for causes of interruption.")
    if user_input["mood_before_sleep"] in ("Sad", "Anxious"):
        tips.append("A calming pre-sleep activity may help ease your mind.")
    if not tips:
        tips.append("Great habits! Keep up your current routine.")
    return tips


def predict_sleep_quality(user_input: dict) -> dict:
    X_new = _build_feature_row(user_input)
    X_new_scaled = scaler.transform(X_new)

    pred_encoded = model.predict(X_new_scaled)[0]
    pred_label = le.inverse_transform([pred_encoded])[0]

    proba = None
    if hasattr(model, "predict_proba"):
        proba_arr = model.predict_proba(X_new_scaled)[0]
        proba = dict(zip(le.classes_, [round(p, 3) for p in proba_arr]))

    tips = _generate_tips(user_input, pred_label)
    return {"predicted_quality": pred_label, "probabilities": proba, "tips": tips}


if __name__ == "__main__":
    sample_input = {
        "sleep_duration_hours": 3.0,
        "exercise_minutes": 30,
        "stress_level": 9,
        "screen_time_minutes": 150,
        "caffeine_intake": "None",
        "mood_before_sleep": "Happy",
        "sleep_interruptions": "No",
    }

    result = predict_sleep_quality(sample_input)
    print("=" * 50)
    print(f"Predicted Sleep Quality: {result['predicted_quality']}")
    print("=" * 50)
    if result["probabilities"]:
        print("Confidence breakdown:")
        for label, p in result["probabilities"].items():
            print(f"  {label}: {p*100:.1f}%")
    print("\nSuggestions:")
    for tip in result["tips"]:
        print(f"  • {tip}")