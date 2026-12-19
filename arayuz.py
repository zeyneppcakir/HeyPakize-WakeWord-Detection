"""
Wake Word "Hey Pakize" - Canlı Tahmin Arayüzü

Eğitim ve inference aynı feature extraction kullanmalı (feature_utils).
Yanlış pozitiflerin sebebi: model genel konuşmayı wake word sanabilir.
"Hey Paket", "Hey Pazar" gibi fonetik benzeri hard negative örnekler kritiktir.
"""
import json
import os
import threading
import time
from datetime import datetime

import joblib
import numpy as np
import sounddevice as sd

from config import DURATION, SAMPLE_RATE
from feature_utils import (
    extract_features,
    compute_rms,
    compute_effective_duration,
    MIN_RMS,
    MIN_EFFECTIVE_DURATION,
)

BEST_MODEL_PATH = "best_model.pkl"
METADATA_PATH = "model_metadata.json"
DEBUG = True
DEBUG_SAVE_RECORDING = False # Son kaydı debug_last_record.wav olarak kaydet


class WakeWordPredictor:
    def __init__(self, model_path=BEST_MODEL_PATH, metadata_path=METADATA_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"{model_path} bulunamadı. Önce train_model.py ile eğitim yapın."
            )
        self.pipeline = joblib.load(model_path)
        self.model = self.pipeline["model"]
        self.scaler = self.pipeline["scaler"]
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.mfcc_cols = self.metadata.get("mfcc_columns", [])
        self.default_threshold = self.metadata.get("default_threshold", 0.25)

    def predict(self, signal, threshold=None):
        """
        Sadece label=1 (Hey Pakize) için olasılık döndürür.
        Ön filtre: RMS çok düşükse veya efektif ses çok kısaysa "algılanmadı" döner.
        """
        if threshold is None:
            threshold = self.default_threshold

        # Ön filtre: sessiz veya çok kısa ses → tahmin yapma, reddet
        rms = compute_rms(signal)
        if rms < MIN_RMS:
            if DEBUG:
                print(f"[DEBUG] Ön filtre: RMS çok düşük ({rms:.4f} < {MIN_RMS}) → algılanmadı")
            return 0.0, False
        eff_dur = compute_effective_duration(signal)
        if eff_dur < MIN_EFFECTIVE_DURATION:
            if DEBUG:
                print(f"[DEBUG] Ön filtre: Efektif ses çok kısa ({eff_dur:.2f}s < {MIN_EFFECTIVE_DURATION}s) → algılanmadı")
            return 0.0, False

        # Eğitimle AYNI feature extraction
        features = extract_features(signal)
        features_2d = features.reshape(1, -1)
        features_scaled = self.scaler.transform(features_2d)

        if not hasattr(self.model, "predict_proba"):
            raise RuntimeError(
                "Model predict_proba desteklemiyor. SVM için probability=True gerekli."
            )

        proba = self.model.predict_proba(features_scaled)[0]
        classes = list(self.model.classes_)
        if 1 not in classes:
            raise ValueError(f"Model sınıf 1 (Hey Pakize) içermiyor. classes={classes}")

        positive_index = classes.index(1)
        positive_confidence = float(proba[positive_index])
        predicted_label = int(classes[int(np.argmax(proba))])
        detected = positive_confidence >= threshold

        if DEBUG:
            print("[DEBUG] --- Canlı tahmin ---")
            print(f"  model.classes_ = {classes}")
            print(f"  full probabilities = {proba}")
            print(f"  predicted_label = {predicted_label}")
            print(f"  positive_confidence = {positive_confidence:.4f}")
            print(f"  threshold = {threshold:.4f}")
            print(f"  detected = {detected}")
            print(f"  feature_shape = {features.shape}")

        return positive_confidence, detected


if __name__ == "__main__":
    try:
        import customtkinter as ctk
    except ImportError:
        print("CustomTkinter yüklü değil. Kurulum: pip install customtkinter")
        exit(1)

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    COLORS = {
        "bg": "#0f0f1a",
        "card": "#1a1a2e",
        "card_border": "#2a2a4a",
        "accent": "#6366f1",
        "accent_hover": "#4f46e5",
        "success": "#10b981",
        "success_hover": "#059669",
        "warning": "#f59e0b",
        "warning_hover": "#d97706",
        "text": "#f1f5f9",
        "text_dim": "#94a3b8",
    }

    class WakeWordApp(ctk.CTk):
        def __init__(self):
            super().__init__()
            self.predictor = None
            self.is_listening = False

            try:
                self.predictor = WakeWordPredictor()
            except FileNotFoundError as e:
                import tkinter.messagebox as mb
                mb.showerror("Hata", str(e))
                self.destroy()
                return

            self.title("Hey Pakize — Wake Word Sistemi")
            self.geometry("480x680")
            self.minsize(420, 620)
            self.configure(fg_color=COLORS["bg"])

            self._build_ui()
            self.protocol("WM_DELETE_WINDOW", self._on_close)

        def _build_ui(self):
            main = ctk.CTkScrollableFrame(
                self, fg_color="transparent", scrollbar_button_color=COLORS["card_border"]
            )
            main.pack(fill="both", expand=True, padx=24, pady=24)

            ctk.CTkLabel(
                main,
                text="Hey Pakize",
                font=ctk.CTkFont(size=36, weight="bold"),
                text_color=COLORS["text"],
            ).pack(anchor="w")
            ctk.CTkLabel(
                main,
                text="Mikrofona konuşun — model \"Hey Pakize\" söylenip söylenmediğini tahmin eder.",
                font=ctk.CTkFont(size=13),
                text_color=COLORS["text_dim"],
            ).pack(anchor="w", pady=(0, 20))

            self._card(main, "SONUÇ: Model ne algıladı?", self._build_result_card)
            self._card(main, "Ne yapmak istiyorsunuz?", self._build_controls_card)
            self._card(main, "Algılama eşiği", self._build_threshold_card)
            self._card(main, "Modelin güveni (sadece label=1)", self._build_probability_card)
            self._card(main, "Geçmiş", self._build_log_card)

        def _card(self, parent, title, build_func):
            frame = ctk.CTkFrame(
                parent,
                fg_color=COLORS["card"],
                corner_radius=14,
                border_width=1,
                border_color=COLORS["card_border"],
            )
            frame.pack(fill="x", pady=(0, 16))
            inner = ctk.CTkFrame(frame, fg_color="transparent")
            inner.pack(fill="x", padx=20, pady=18)
            ctk.CTkLabel(
                inner,
                text=title,
                font=ctk.CTkFont(size=14, weight="bold"),
                text_color=COLORS["text_dim"],
            ).pack(anchor="w", pady=(0, 14))
            build_func(inner)

        def _build_result_card(self, frame):
            self.result_var = ctk.StringVar(value="Henüz test yok")
            self.result_sub_var = ctk.StringVar(
                value="Tek seferlik test veya sürekli dinleme başlatın."
            )
            self.result_label = ctk.CTkLabel(
                frame,
                textvariable=self.result_var,
                font=ctk.CTkFont(size=28, weight="bold"),
                text_color=COLORS["text_dim"],
            )
            self.result_label.pack(anchor="w")
            ctk.CTkLabel(
                frame,
                textvariable=self.result_sub_var,
                font=ctk.CTkFont(size=13),
                text_color=COLORS["text_dim"],
            ).pack(anchor="w", pady=(4, 0))

        def _show_result(self, triggered, prob):
            if triggered:
                self.result_var.set("✓ ALGILANDI")
                self.result_sub_var.set(
                    f"Model \"Hey Pakize\" duydu. (Güven: %{prob * 100:.0f})"
                )
                self.result_label.configure(text_color=COLORS["success"])
            else:
                self.result_var.set("✗ ALGILANMADI")
                self.result_sub_var.set(
                    f"Model \"Hey Pakize\" duymadı. (Güven: %{prob * 100:.0f})"
                )
                self.result_label.configure(text_color="#ef4444")

        def _build_threshold_card(self, frame):
            ctk.CTkLabel(
                frame,
                text="Olasılık bu değerin ÜZERİNDEYSE \"Hey Pakize\" algılandı sayılır. "
                "Yüksek = daha az yanlış alarm, düşük = daha hassas.",
                font=ctk.CTkFont(size=12),
                text_color=COLORS["text_dim"],
                wraplength=400,
                justify="left",
            ).pack(anchor="w", pady=(0, 12))
            self.threshold = ctk.DoubleVar(value=self.predictor.default_threshold)
            self.th_label = ctk.CTkLabel(
                frame,
                text=f"Eşik: %{self.threshold.get() * 100:.0f}",
                font=ctk.CTkFont(size=18, weight="bold"),
                text_color=COLORS["accent"],
            )
            self.th_label.pack(anchor="w", pady=(0, 8))

            def on_change(v):
                self.th_label.configure(text=f"Eşik: %{float(v) * 100:.0f}")

            ctk.CTkSlider(
                frame,
                from_=0.1,
                to=0.95,
                variable=self.threshold,
                number_of_steps=17,
                command=on_change,
                progress_color=COLORS["accent"],
                button_color=COLORS["accent"],
                button_hover_color=COLORS["accent_hover"],
            ).pack(fill="x")

        def _build_probability_card(self, frame):
            ctk.CTkLabel(
                frame,
                text="Model \"Hey Pakize\" duyduğuna ne kadar emin? (0–100%) — sadece pozitif sınıf.",
                font=ctk.CTkFont(size=12),
                text_color=COLORS["text_dim"],
                wraplength=400,
            ).pack(anchor="w", pady=(0, 8))
            self.prob_var = ctk.StringVar(value="—")
            self.prob_bar = ctk.DoubleVar(value=0)
            ctk.CTkLabel(
                frame,
                textvariable=self.prob_var,
                font=ctk.CTkFont(size=26, weight="bold"),
                text_color=COLORS["text"],
            ).pack(anchor="w")
            ctk.CTkProgressBar(
                frame,
                variable=self.prob_bar,
                width=280,
                height=14,
                corner_radius=7,
                progress_color=COLORS["success"],
                fg_color="#2a2a4a",
            ).pack(fill="x", pady=(8, 0))

        def _build_controls_card(self, frame):
            btn_f = ctk.CTkFrame(frame, fg_color="transparent")
            btn_f.pack(fill="x")
            ctk.CTkButton(
                btn_f,
                text="🎤  Tek Seferlik Test",
                font=ctk.CTkFont(size=14, weight="bold"),
                height=48,
                corner_radius=12,
                fg_color=COLORS["accent"],
                hover_color=COLORS["accent_hover"],
                command=self._single_test,
            ).pack(side="left", padx=(0, 12))
            self.listen_btn = ctk.CTkButton(
                btn_f,
                text="▶  Sürekli Dinlemeyi Başlat",
                font=ctk.CTkFont(size=14, weight="bold"),
                height=48,
                corner_radius=12,
                fg_color=COLORS["success"],
                hover_color=COLORS["success_hover"],
                command=self._toggle_listen,
            )
            self.listen_btn.pack(side="left")

        def _build_log_card(self, frame):
            self.log_text = ctk.CTkTextbox(
                frame,
                height=100,
                font=ctk.CTkFont(size=12),
                fg_color="#0d0d14",
                text_color=COLORS["text_dim"],
                wrap="word",
                border_width=1,
                border_color=COLORS["card_border"],
                corner_radius=8,
            )
            self.log_text.pack(fill="x")
            self._log("Uygulama hazır. Mikrofonu test edin.")

        def _log(self, msg):
            ts = datetime.now().strftime("%H:%M:%S")
            self.log_text.insert("end", f"[{ts}] {msg}\n")
            self.log_text.see("end")

        def _set_waiting(self, text):
            self.result_var.set(text)
            self.result_sub_var.set("")
            self.result_label.configure(text_color=COLORS["text_dim"])

        def _update_prob(self, prob):
            self.prob_var.set(f"%{prob * 100:.0f}")
            self.prob_bar.set(prob)

        def _save_debug_recording(self, recording):
            """Son kaydı debug_last_record.wav olarak kaydeder (canlı giriş kontrolü)."""
            if not DEBUG_SAVE_RECORDING:
                return
            path = os.path.join(os.path.dirname(__file__), "debug_last_record.wav")
            try:
                import soundfile as sf
                sf.write(path, recording, SAMPLE_RATE)
            except ImportError:
                try:
                    from scipy.io import wavfile
                    wavfile.write(path, SAMPLE_RATE, (recording * 32767).astype(np.int16))
                except Exception:
                    return
            except Exception as e:
                if DEBUG:
                    print(f"[DEBUG] Kayıt kaydedilemedi: {e}")
                return
            if DEBUG:
                print(f"[DEBUG] Kayıt kaydedildi: {path}")

        def _single_test(self):
            def run():
                self.after(0, lambda: self._set_waiting("Kayıt alınıyor..."))
                self.after(0, lambda: self._update_prob(0))
                recording = sd.rec(
                    int(SAMPLE_RATE * DURATION),
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                )
                sd.wait()
                rec_flat = recording.flatten()
                self.after(0, lambda r=rec_flat: self._save_debug_recording(r))
                threshold = self.threshold.get()
                prob, triggered = self.predictor.predict(rec_flat, threshold=threshold)
                self.after(0, lambda: self._update_prob(prob))
                self.after(0, lambda: self._show_result(triggered, prob))
                if triggered:
                    self.after(0, lambda: self._log("✓ Hey Pakize algılandı!"))
                else:
                    self.after(0, lambda: self._log(f"✗ Algılanmadı (güven: %{prob*100:.0f})"))

            threading.Thread(target=run, daemon=True).start()

        def _toggle_listen(self):
            if self.is_listening:
                self.is_listening = False
                self._set_waiting("Dinleme durduruldu.")
                self._log("Dinleme durduruldu.")
                self.listen_btn.configure(
                    text="▶  Sürekli Dinlemeyi Başlat",
                    fg_color=COLORS["success"],
                )
                return
            self.is_listening = True
            self.listen_btn.configure(
                text="⏹  Dinlemeyi Durdur",
                fg_color=COLORS["warning"],
            )
            self._set_waiting("Dinleniyor...")
            self._log("Sürekli dinleme başladı.")
            threading.Thread(target=self._listen_loop, daemon=True).start()

        def _listen_loop(self):
            while self.is_listening:
                recording = sd.rec(
                    int(SAMPLE_RATE * DURATION),
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                )
                sd.wait()
                if not self.is_listening:
                    break
                rec_flat = recording.flatten()
                self.after(0, lambda r=rec_flat: self._save_debug_recording(r))
                prob, triggered = self.predictor.predict(
                    rec_flat, threshold=self.threshold.get()
                )
                self.after(0, lambda p=prob: self._update_prob(p))
                self.after(0, lambda: self._show_result(triggered, prob))
                if triggered:
                    self.after(0, lambda: self._log("✓ Hey Pakize algılandı!"))
                    time.sleep(0.5)

        def _on_close(self):
            self.is_listening = False
            time.sleep(0.25)
            self.destroy()

    app = WakeWordApp()
    app.mainloop()
