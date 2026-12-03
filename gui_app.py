"""
gui_app.py
----------
Desktop GUI for the Sleep Quality Predictor, built with Tkinter (no extra
install needed - Tkinter ships with Python on Windows).

Matches the UI layout from the project brief:
    - Sleep Duration, Bedtime, Wake-up Time
    - Caffeine Intake (dropdown)
    - Exercise Duration, Screen Time Before Bed
    - Stress Level (slider 0-10)
    - Mood Before Sleep (dropdown)
    - Sleep Interruptions (Yes/No radio)
    - Predict / Reset buttons
    - Output: predicted quality + personalized tips
    - Track History (table of past predictions)

Run:
    python gui_app.py

Requires models/best_model.pkl, models/scaler.pkl, models/label_encoder.pkl,
models/meta.json to exist -> run train.py first if they don't.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ---- Color / style palette (soft blues & purples, per brief) -----------------
BG_COLOR = "#F4F1FB"
PRIMARY = "#6C63FF"
PRIMARY_DARK = "#4B44C7"
ACCENT_GOOD = "#4CAF50"
ACCENT_AVG = "#FF9800"
ACCENT_POOR = "#E53935"
TEXT_COLOR = "#2E2A4A"
CARD_BG = "#FFFFFF"

QUALITY_COLORS = {"Good": ACCENT_GOOD, "Average": ACCENT_AVG, "Poor": ACCENT_POOR}


def load_artifacts():
    try:
        model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
        scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        label_encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
        with open(os.path.join(MODELS_DIR, "meta.json")) as f:
            meta = json.load(f)
        return model, scaler, label_encoder, meta
    except FileNotFoundError:
        return None, None, None, None


class SleepQualityApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sleep Quality Predictor")
        self.root.geometry("560x780")
        self.root.configure(bg=BG_COLOR)
        self.root.resizable(False, False)

        self.model, self.scaler, self.label_encoder, self.meta = load_artifacts()
        self.history = []

        self._build_ui()

        if self.model is None:
            messagebox.showwarning(
                "Model not found",
                "No trained model found in models/. Please run 'python train.py' "
                "first, then restart this app.",
            )

    # ------------------------------------------------------------------
    def _build_ui(self):
        header = tk.Frame(self.root, bg=PRIMARY, height=90)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header, text="🌙  Sleep Quality Predictor", font=("Segoe UI", 18, "bold"),
            bg=PRIMARY, fg="white",
        ).pack(pady=(14, 0))
        tk.Label(
            header, text="A smart way to monitor and improve your sleep",
            font=("Segoe UI", 10), bg=PRIMARY, fg="#E8E6FF",
        ).pack()

        body = tk.Frame(self.root, bg=BG_COLOR)
        body.pack(fill="both", expand=True, padx=18, pady=14)

        card = tk.Frame(body, bg=CARD_BG, highlightbackground="#DDDAF0", highlightthickness=1)
        card.pack(fill="x", pady=(0, 12))
        inner = tk.Frame(card, bg=CARD_BG)
        inner.pack(fill="x", padx=16, pady=14)

        # Sleep duration
        self.sleep_duration_var = tk.DoubleVar(value=7.0)
        self._add_labeled_row(inner, "Sleep Duration (hours)", 0)
        tk.Spinbox(
            inner, from_=0, to=14, increment=0.5, textvariable=self.sleep_duration_var,
            width=10, font=("Segoe UI", 10),
        ).grid(row=0, column=1, sticky="w", pady=6)

        # Bedtime / wake-up (24h numeric hour for simplicity, e.g. 23.5 = 11:30 PM)
        self.bedtime_var = tk.StringVar(value="23:00")
        self._add_labeled_row(inner, "Bedtime (HH:MM, 24h)", 1)
        tk.Entry(inner, textvariable=self.bedtime_var, width=12, font=("Segoe UI", 10)).grid(
            row=1, column=1, sticky="w", pady=6
        )

        self.wakeup_var = tk.StringVar(value="06:30")
        self._add_labeled_row(inner, "Wake-up Time (HH:MM, 24h)", 2)
        tk.Entry(inner, textvariable=self.wakeup_var, width=12, font=("Segoe UI", 10)).grid(
            row=2, column=1, sticky="w", pady=6
        )

        # Caffeine intake
        self.caffeine_var = tk.StringVar(value="Low")
        self._add_labeled_row(inner, "Caffeine Intake", 3)
        ttk.Combobox(
            inner, textvariable=self.caffeine_var, state="readonly", width=14,
            values=["None", "Low", "Moderate", "High"],
        ).grid(row=3, column=1, sticky="w", pady=6)

        # Exercise duration
        self.exercise_var = tk.IntVar(value=20)
        self._add_labeled_row(inner, "Exercise Duration (min)", 4)
        tk.Spinbox(
            inner, from_=0, to=180, increment=5, textvariable=self.exercise_var,
            width=10, font=("Segoe UI", 10),
        ).grid(row=4, column=1, sticky="w", pady=6)

        # Screen time
        self.screen_var = tk.IntVar(value=60)
        self._add_labeled_row(inner, "Screen Time Before Bed (min)", 5)
        tk.Spinbox(
            inner, from_=0, to=300, increment=10, textvariable=self.screen_var,
            width=10, font=("Segoe UI", 10),
        ).grid(row=5, column=1, sticky="w", pady=6)

        # Stress level slider
        self.stress_var = tk.IntVar(value=5)
        self._add_labeled_row(inner, "Stress Level (0-10)", 6)
        stress_frame = tk.Frame(inner, bg=CARD_BG)
        stress_frame.grid(row=6, column=1, sticky="w", pady=6)
        tk.Scale(
            stress_frame, from_=0, to=10, orient="horizontal", variable=self.stress_var,
            bg=CARD_BG, length=160, showvalue=True, troughcolor="#E8E6FF",
        ).pack()

        # Mood
        self.mood_var = tk.StringVar(value="Neutral")
        self._add_labeled_row(inner, "Mood Before Sleep", 7)
        ttk.Combobox(
            inner, textvariable=self.mood_var, state="readonly", width=14,
            values=["Happy", "Neutral", "Sad", "Anxious"],
        ).grid(row=7, column=1, sticky="w", pady=6)

        # Sleep interruptions
        self.interrupt_var = tk.StringVar(value="No")
        self._add_labeled_row(inner, "Sleep Interruptions", 8)
        radio_frame = tk.Frame(inner, bg=CARD_BG)
        radio_frame.grid(row=8, column=1, sticky="w", pady=6)
        tk.Radiobutton(
            radio_frame, text="No", variable=self.interrupt_var, value="No", bg=CARD_BG
        ).pack(side="left")
        tk.Radiobutton(
            radio_frame, text="Yes", variable=self.interrupt_var, value="Yes", bg=CARD_BG
        ).pack(side="left")

        # Buttons
        btn_frame = tk.Frame(body, bg=BG_COLOR)
        btn_frame.pack(fill="x", pady=(2, 10))
        tk.Button(
            btn_frame, text="Predict Sleep Quality", bg=PRIMARY, fg="white",
            font=("Segoe UI", 11, "bold"), relief="flat", padx=14, pady=8,
            activebackground=PRIMARY_DARK, activeforeground="white",
            command=self.predict,
        ).pack(side="left", padx=(0, 8))
        tk.Button(
            btn_frame, text="Reset Inputs", bg="#EDEBFA", fg=TEXT_COLOR,
            font=("Segoe UI", 10), relief="flat", padx=14, pady=8,
            command=self.reset_inputs,
        ).pack(side="left")

        # Output section
        self.output_card = tk.Frame(body, bg=CARD_BG, highlightbackground="#DDDAF0", highlightthickness=1)
        self.output_card.pack(fill="x", pady=(0, 12))
        out_inner = tk.Frame(self.output_card, bg=CARD_BG)
        out_inner.pack(fill="x", padx=16, pady=14)

        self.result_label = tk.Label(
            out_inner, text="Predicted Sleep Quality: —", font=("Segoe UI", 13, "bold"),
            bg=CARD_BG, fg=TEXT_COLOR,
        )
        self.result_label.pack(anchor="w")

        self.tips_label = tk.Label(
            out_inner, text="Fill in your details and click Predict.",
            font=("Segoe UI", 9), bg=CARD_BG, fg="#5B5578", justify="left", wraplength=480,
        )
        self.tips_label.pack(anchor="w", pady=(6, 0))

        # History
        hist_label = tk.Label(
            body, text="Past Predictions", font=("Segoe UI", 10, "bold"), bg=BG_COLOR, fg=TEXT_COLOR
        )
        hist_label.pack(anchor="w")

        columns = ("time", "quality", "duration", "stress")
        self.history_table = ttk.Treeview(body, columns=columns, show="headings", height=6)
        for col, label, width in [
            ("time", "Time", 130), ("quality", "Predicted", 90),
            ("duration", "Sleep (hrs)", 90), ("stress", "Stress", 70),
        ]:
            self.history_table.heading(col, text=label)
            self.history_table.column(col, width=width, anchor="center")
        self.history_table.pack(fill="both", expand=True, pady=(4, 0))

    def _add_labeled_row(self, parent, text, row):
        tk.Label(
            parent, text=text, font=("Segoe UI", 10), bg=CARD_BG, fg=TEXT_COLOR, anchor="w",
        ).grid(row=row, column=0, sticky="w", pady=6, padx=(0, 10))

    # ------------------------------------------------------------------
    def _parse_time_to_hour(self, value, field_name):
        try:
            h, m = value.strip().split(":")
            h, m = int(h), int(m)
            if not (0 <= h <= 23 and 0 <= m <= 59):
                raise ValueError
            return h + m / 60.0
        except Exception:
            raise ValueError(f"{field_name} must be in HH:MM 24-hour format, e.g. 23:30")

    def reset_inputs(self):
        self.sleep_duration_var.set(7.0)
        self.bedtime_var.set("23:00")
        self.wakeup_var.set("06:30")
        self.caffeine_var.set("Low")
        self.exercise_var.set(20)
        self.screen_var.set(60)
        self.stress_var.set(5)
        self.mood_var.set("Neutral")
        self.interrupt_var.set("No")
        self.result_label.config(text="Predicted Sleep Quality: —", fg=TEXT_COLOR)
        self.tips_label.config(text="Fill in your details and click Predict.")

    def _generate_tips(self, inputs, predicted_quality):
        tips = []
        if predicted_quality != "Good":
            if inputs["screen_time_min"] > 45:
                tips.append("Try reducing screen time by 30 minutes before bed.")
            if inputs["exercise_duration_min"] < 20:
                tips.append("Increase your exercise duration for better sleep.")
            if inputs["stress_level"] >= 7:
                tips.append("Consider relaxation techniques (breathing, meditation) to lower stress before bed.")
            if inputs["caffeine_intake"] in ("Moderate", "High"):
                tips.append("Cut back on caffeine, especially in the afternoon/evening.")
            if inputs["sleep_duration_hours"] < 6.5:
                tips.append("Aim for at least 7 hours of sleep per night.")
            if inputs["sleep_interruptions"] == "Yes":
                tips.append("Identify what's causing nighttime interruptions (noise, light, devices).")
        if not tips:
            tips.append("Great habits! Keep maintaining your current sleep routine.")
        return tips

    def predict(self):
        if self.model is None:
            messagebox.showerror("Model missing", "Please run 'python train.py' first.")
            return

        try:
            bedtime_hour = self._parse_time_to_hour(self.bedtime_var.get(), "Bedtime")
            wakeup_hour = self._parse_time_to_hour(self.wakeup_var.get(), "Wake-up time")
        except ValueError as e:
            messagebox.showerror("Invalid input", str(e))
            return

        caffeine_map = self.meta["caffeine_map"]
        mood_map = self.meta["mood_map"]
        interruption_map = self.meta["interruption_map"]

        inputs = {
            "sleep_duration_hours": self.sleep_duration_var.get(),
            "bedtime_hour": bedtime_hour,
            "wakeup_hour": wakeup_hour,
            "caffeine_intake": self.caffeine_var.get(),
            "exercise_duration_min": self.exercise_var.get(),
            "screen_time_min": self.screen_var.get(),
            "stress_level": self.stress_var.get(),
            "mood_before_sleep": self.mood_var.get(),
            "sleep_interruptions": self.interrupt_var.get(),
        }

        feature_row = pd.DataFrame(
            [
                {
                    "sleep_duration_hours": inputs["sleep_duration_hours"],
                    "bedtime_hour": inputs["bedtime_hour"],
                    "wakeup_hour": inputs["wakeup_hour"],
                    "caffeine_intake": caffeine_map[inputs["caffeine_intake"]],
                    "exercise_duration_min": inputs["exercise_duration_min"],
                    "screen_time_min": inputs["screen_time_min"],
                    "stress_level": inputs["stress_level"],
                    "mood_before_sleep": mood_map[inputs["mood_before_sleep"]],
                    "sleep_interruptions": interruption_map[inputs["sleep_interruptions"]],
                }
            ],
            columns=self.meta["feature_cols"],
        )

        scaled = self.scaler.transform(feature_row)
        pred_encoded = self.model.predict(scaled)[0]
        predicted_quality = self.label_encoder.inverse_transform([pred_encoded])[0]

        color = QUALITY_COLORS.get(predicted_quality, TEXT_COLOR)
        self.result_label.config(text=f"Predicted Sleep Quality: {predicted_quality}", fg=color)

        tips = self._generate_tips(inputs, predicted_quality)
        self.tips_label.config(text="\n".join(f"• {t}" for t in tips))

        timestamp = datetime.now().strftime("%H:%M:%S")
        self.history_table.insert(
            "", 0,
            values=(timestamp, predicted_quality, inputs["sleep_duration_hours"], inputs["stress_level"]),
        )


def main():
    root = tk.Tk()
    app = SleepQualityApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
