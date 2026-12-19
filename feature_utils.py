"""
Ortak feature extraction modülü.
Eğitim ve canlı tahmin hattında BİREBİR AYNI fonksiyon kullanılmalı.

Feature değişikliği sonrası: create_mfcc_csv.py --augment ve train_model.py
yeniden çalıştırılmalı (model eski feature boyutuyla uyumsuz olur).

TEKNİK NOT — Sınıf ayrımı:
Model "Hey Paket", "Hey Pazar", genel konuşma veya "Hey ..." yapısını wake word
sanabiliyor. Bu yüzden fonetik olarak yakın hard negative örnekler kritiktir.
Feature seti: delta-delta + zaman segmentleri ile ayırt etme gücü artırılır.
"""
import numpy as np
import librosa

from config import (
    SAMPLE_RATE,
    DURATION,
    SAMPLES_PER_TRACK,
    N_MFCC,
    N_FFT,
    HOP_LENGTH,
)

# Delta-delta ve 3-segment özellikleri ayırt etme gücünü artırır
INCLUDE_DELTA_DELTA = True
N_SEGMENTS = 3


def _normalize_signal(signal):
    """
    Maksimum mutlak değere göre sinyali normalize eder.
    Eğitim ve canlı tahminde birebir aynı uygulanmalı.
    """
    signal = np.asarray(signal, dtype=np.float64)
    peak = np.abs(signal).max()
    if peak > 1e-8:
        signal = signal / peak
    return signal


def _compute_mfcc_stats(mfcc_t):
    """MFCC matrisinden mean ve std üretir."""
    m_mean = np.mean(mfcc_t, axis=0)
    m_std = np.std(mfcc_t, axis=0)
    m_std = np.where(m_std == 0, 1e-8, m_std)
    return m_mean, m_std


def extract_features(signal):
    """
    Ses sinyalinden öznitelik vektörü üretir:
    - MFCC mean, std
    - delta mean, std
    - delta-delta mean, std
    - 3 segment (baş, orta, son): her biri için MFCC mean, std
    Zamanı ezmez; segmentler temporal bilgiyi korur.
    """
    signal = _normalize_signal(signal)
    if len(signal) > SAMPLES_PER_TRACK:
        signal = signal[:SAMPLES_PER_TRACK]
    else:
        padding = SAMPLES_PER_TRACK - len(signal)
        signal = np.pad(signal, (0, padding), mode="constant", constant_values=0)

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    delta = librosa.feature.delta(mfcc)
    mfcc_t = mfcc.T
    delta_t = delta.T

    mfcc_mean, mfcc_std = _compute_mfcc_stats(mfcc_t)
    delta_mean, delta_std = _compute_mfcc_stats(delta_t)

    features = np.concatenate([mfcc_mean, mfcc_std, delta_mean, delta_std])

    if INCLUDE_DELTA_DELTA:
        delta2 = librosa.feature.delta(mfcc, order=2)
        delta2_t = delta2.T
        d2_mean, d2_std = _compute_mfcc_stats(delta2_t)
        features = np.concatenate([features, d2_mean, d2_std])

    # 3 segment: baş, orta, son — temporal yapıyı korur
    n_frames = mfcc_t.shape[0]
    seg_len = n_frames // N_SEGMENTS
    for i in range(N_SEGMENTS):
        start = i * seg_len
        end = (i + 1) * seg_len if i < N_SEGMENTS - 1 else n_frames
        seg_t = mfcc_t[start:end]
        if seg_t.shape[0] > 0:
            s_mean, s_std = _compute_mfcc_stats(seg_t)
            features = np.concatenate([features, s_mean, s_std])
        else:
            features = np.concatenate([features, np.zeros(N_MFCC * 2)])

    return features


def get_feature_column_names():
    """Sütun isimlerini dinamik üretir (mfcc.csv ile uyumlu)."""
    names = []
    for i in range(N_MFCC):
        names.append(f"MFCC_{i+1}_mean")
    for i in range(N_MFCC):
        names.append(f"MFCC_{i+1}_std")
    for i in range(N_MFCC):
        names.append(f"MFCC_{i+1}_delta_mean")
    for i in range(N_MFCC):
        names.append(f"MFCC_{i+1}_delta_std")
    if INCLUDE_DELTA_DELTA:
        for i in range(N_MFCC):
            names.append(f"MFCC_{i+1}_delta2_mean")
        for i in range(N_MFCC):
            names.append(f"MFCC_{i+1}_delta2_std")
    for seg in range(N_SEGMENTS):
        for i in range(N_MFCC):
            names.append(f"MFCC_{i+1}_seg{seg+1}_mean")
        for i in range(N_MFCC):
            names.append(f"MFCC_{i+1}_seg{seg+1}_std")
    return names


def compute_rms(signal):
    """RMS enerji (0–1 aralığında normalize sinyal için)."""
    return float(np.sqrt(np.mean(np.asarray(signal, dtype=np.float64) ** 2)))


def compute_effective_duration(signal, top_db=25):
    """
    Efektif ses süresi (saniye). Trim ile baş/sondaki sessizlik atılır.
    Çok kısa ise gerçek konuşma yok demektir.
    """
    signal = np.asarray(signal, dtype=np.float64)
    try:
        trimmed, _ = librosa.effects.trim(signal, top_db=top_db)
        return len(trimmed) / SAMPLE_RATE
    except Exception:
        return 0.0


# Ön filtre eşikleri (arayuz ve test_phrases için)
MIN_RMS = 0.003  # Bu altında sessiz sayılır (düşük mikrofon için gevşek)
MIN_EFFECTIVE_DURATION = 0.12  # saniye; kısa "Hey Pakize" için düşürüldü
