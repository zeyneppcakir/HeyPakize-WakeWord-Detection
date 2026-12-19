"""
Canlı benzeri test: farklı ifadeler için predicted_label, positive_confidence,
RMS enerji ve efektif ses süresi. Yanlış pozitif örnekleri ayırt etmeye yardımcı olur.

Sorun: Model "Hey Paket", "Hey Pazar", genel konuşma veya "Hey ..." yapısını
wake word sanabiliyor. Fonetik olarak yakın hard negative örnekler kritiktir.

Kullanım:
  python test_phrases.py                    # test_sesler/ klasöründeki WAV'ları test eder
  python test_phrases.py path/to/folder     # Özel klasör

test_sesler/ altına şu isimlerle WAV ekleyin:
  hey_pakize_*.wav, hey_paket_*.wav, hey_pazar_*.wav
  merhaba_*.wav, sessizlik_*.wav, rastgele_*.wav
"""
import os
import sys
import glob
import joblib
import json
import numpy as np
import librosa
from config import SAMPLE_RATE
from feature_utils import (
    extract_features,
    compute_rms,
    compute_effective_duration,
)

BEST_MODEL_PATH = "best_model.pkl"
METADATA_PATH = "model_metadata.json"
DEFAULT_TEST_DIR = "test_sesler"


def load_predictor():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    pipeline = joblib.load(BEST_MODEL_PATH)
    mfcc_cols = meta.get("mfcc_columns", [])
    return pipeline, mfcc_cols


def predict_file(pipeline, mfcc_cols, wav_path):
    signal, _ = librosa.load(wav_path, sr=SAMPLE_RATE)
    rms = compute_rms(signal)
    eff_dur = compute_effective_duration(signal)
    features = extract_features(signal)
    X = features.reshape(1, -1)
    scaler = pipeline["scaler"]
    model = pipeline["model"]
    X_sc = scaler.transform(X)
    proba = model.predict_proba(X_sc)[0]
    classes = list(model.classes_)
    pos_idx = classes.index(1) if 1 in classes else 0
    pos_conf = float(proba[pos_idx])
    pred = int(classes[np.argmax(proba)])
    return pred, pos_conf, rms, eff_dur


def main():
    test_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TEST_DIR
    if not os.path.isdir(test_dir):
        print(f"Klasör yok: {test_dir}")
        print("Önce test_sesler/ oluşturup WAV ekleyin.")
        return

    try:
        pipeline, mfcc_cols = load_predictor()
    except FileNotFoundError as e:
        print(f"Model bulunamadı: {e}")
        print("Önce create_mfcc_csv.py --augment ve train_model.py çalıştırın.")
        return

    wavs = sorted(glob.glob(os.path.join(test_dir, "*.wav")))
    if not wavs:
        print(f"{test_dir} içinde WAV yok.")
        return

    print("Dosya                    | pred | pos_conf | rms     | eff_dur(s)")
    print("-" * 65)
    results = []
    for path in wavs:
        fn = os.path.basename(path)
        try:
            pred, conf, rms, eff_dur = predict_file(pipeline, mfcc_cols, path)
            results.append((fn, pred, conf, rms, eff_dur))
            print(f"{fn:25} | {pred}    | {conf:.4f}  | {rms:.4f}  | {eff_dur:.2f}")
        except Exception as e:
            print(f"{fn:25} | ERR  | {e}")

    print("\n--- Yorum ---")
    if results:
        confs = [r[2] for r in results]
        rms_vals = [r[3] for r in results]
        eff_vals = [r[4] for r in results]
        if max(confs) - min(confs) < 0.15:
            print("Skorlar birbirine çok yakın. Veri/feature iyileştirmesi gerekebilir.")
        else:
            print("Sınıflar ayrışıyor gibi. Threshold ile ince ayar yapın.")
        low_rms = [r for r in results if r[3] < 0.02]
        short_eff = [r for r in results if r[4] < 0.2]
        if low_rms:
            print(f"Düşük RMS ({len(low_rms)}): sessiz veya çok zayıf kayıt.")
        if short_eff:
            print(f"Kısa efektif ses ({len(short_eff)}): gerçek konuşma olmayabilir.")


if __name__ == "__main__":
    main()
