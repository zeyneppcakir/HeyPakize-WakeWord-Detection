"""
Pozitif veri kalite kontrolü.
Başında/sonunda uzun boşluk, düşük ses, vb. tespit eder.
Kötü veri sayıyı artırır ama kaliteyi düşürür.
"""
import os
import numpy as np
import librosa
from config import SAMPLE_RATE, DURATION
from feature_utils import extract_features

DATASET_PATH = "dataset"
POSITIVE_PATH = os.path.join(DATASET_PATH, "positive")
SILENCE_THRESH = 0.02  # Bu altında sessiz sayılır
MIN_ENERGY_RATIO = 0.1  # Peak'e göre min ortalama enerji
LEADING_TRAILING_SILENCE_RATIO = 0.4  # Baş/sonda sessizlik oranı sınırı


def _trim_silence(signal, top_db=25):
    """Sinyalin başındaki/sonundaki sessizliği tespit için."""
    trimmed, _ = librosa.effects.trim(signal, top_db=top_db)
    return trimmed


def audit_file(filepath):
    """Tek dosyayı analiz et. Sorun varsa açıklama döner."""
    try:
        signal, _ = librosa.load(filepath, sr=SAMPLE_RATE)
    except Exception as e:
        return [f"Yüklenemedi: {e}"]

    issues = []
    peak = np.abs(signal).max()
    if peak < 1e-5:
        issues.append("Sinyal yok / çok düşük")
        return issues

    rms = np.sqrt(np.mean(signal ** 2))
    if rms / (peak + 1e-8) < MIN_ENERGY_RATIO:
        issues.append("Ortalama enerji düşük (boşluklu?)")

    # Başta/sonda sessizlik
    n = len(signal)
    chunk = n // 10
    head_energy = np.sqrt(np.mean(signal[:chunk] ** 2))
    tail_energy = np.sqrt(np.mean(signal[-chunk:] ** 2))
    if head_energy < SILENCE_THRESH * peak and tail_energy < SILENCE_THRESH * peak:
        pass  # her iki ucunda sessizlik
    if head_energy < SILENCE_THRESH * peak:
        issues.append("Başta uzun sessizlik")
    if tail_energy < SILENCE_THRESH * peak:
        issues.append("Sonda uzun sessizlik")

    # Çok kısa efektif ses
    try:
        trimmed = _trim_silence(signal)
        if len(trimmed) < SAMPLE_RATE * 0.3:
            issues.append("Efektif ses < 0.3 sn (kelime eksik?)")
    except Exception:
        pass

    return issues


def main():
    if not os.path.exists(POSITIVE_PATH):
        print(f"{POSITIVE_PATH} bulunamadı.")
        return

    files = sorted([f for f in os.listdir(POSITIVE_PATH) if f.lower().endswith(".wav") and "_aug" not in f])
    print(f"Pozitif dosya sayısı: {len(files)}\n")

    bad = []
    for fn in files:
        path = os.path.join(POSITIVE_PATH, fn)
        issues = audit_file(path)
        if issues:
            bad.append((fn, issues))
            print(f"  [!] {fn}")
            for i in issues:
                print(f"      - {i}")

    if not bad:
        print("Sorunlu dosya bulunamadı.")
    else:
        print(f"\nToplam {len(bad)} dosyada sorun tespit edildi.")
        print("Bu dosyaları dinleyip gerekirse dataset/positive'tan kaldırın.")


if __name__ == "__main__":
    main()
