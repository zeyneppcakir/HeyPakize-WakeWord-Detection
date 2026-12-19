"""
MFCC CSV oluşturucu.
dataset/positive ve dataset/negative klasörlerinden WAV dosyalarını okuyup
tek mfcc.csv üretir. Feature extraction feature_utils modülünden alınır.

TEKNİK NOT — Hard Negative:
Model "Hey Paket", "Hey Pazar", genel konuşma veya "Hey ..." yapısını wake word
sanabiliyor. Fonetik olarak yakın hard negative örnekler kritiktir. Negatif sınıfa:
  - Konuşma içeren örnekler (genel diyalog, cümleler)
  - "Hey Paket", "Hey Pazar", "Hey", "Pakize" gibi fonetik benzerleri
  - Kısa insan konuşmaları, arka plan gürültüsü
Bunlar olmadan model "konuşma var = Hey Pakize" öğrenebilir.

Augmentasyon: --augment ile pozitif örneklere gürültü, zaman esnetme, pitch
eklenir; negatiflere hafif gürültü eklenebilir. Dengeli veri için önerilir.
"""
import argparse
import os
import pandas as pd
import numpy as np
import librosa

from config import SAMPLE_RATE
from feature_utils import extract_features, get_feature_column_names

DATASET_PATH = "dataset"
OUTPUT_CSV = "mfcc.csv"

# Güvenli augmentasyon (sınıfı sağlamlaştır, tanınmaz yapma)
NOISE_FACTOR = 0.008  # Hafif beyaz gürültü
TIME_STRETCH_RATES = [0.96, 1.04]  # Çok hafif speed (0.95–1.05)
PITCH_SHIFT_SEMITONES = [0.3, -0.3]  # Çok küçük pitch değişim


def _augment_signal(signal, sr, variant):
    """Tek bir augmentasyon uygular. signal zaten float numpy."""
    if variant == "noise":
        noise = np.random.RandomState(42).randn(len(signal)) * NOISE_FACTOR
        return signal + noise
    if variant == "time_stretch":
        rate = np.random.RandomState(43).choice(TIME_STRETCH_RATES)
        return librosa.effects.time_stretch(signal, rate=rate)
    if variant == "pitch":
        n_steps = np.random.RandomState(44).choice(PITCH_SHIFT_SEMITONES)
        return librosa.effects.pitch_shift(signal, sr=sr, n_steps=n_steps)
    return signal


def _process_file(file_path, label, augment=False, is_positive=False):
    """Dosyayı yükleyip feature çıkarır; augment=True ise ek varyantlar üretir."""
    rows = []
    try:
        signal, _ = librosa.load(file_path, sr=SAMPLE_RATE)
        features = extract_features(signal)
        rows.append((list(features), "orig"))
        if augment and is_positive:
            for v in ["noise", "time_stretch", "pitch"]:
                try:
                    aug_signal = _augment_signal(signal, SAMPLE_RATE, v)
                    features_aug = extract_features(aug_signal)
                    rows.append((list(features_aug), v))
                except Exception:
                    pass
        elif augment and not is_positive:
            # Negatiflere sadece çok hafif gürültü (opsiyonel)
            try:
                aug_signal = _augment_signal(signal, SAMPLE_RATE, "noise")
                features_aug = extract_features(aug_signal)
                rows.append((list(features_aug), "noise"))
            except Exception:
                pass
    except Exception as e:
        raise e
    return rows


def main():
    parser = argparse.ArgumentParser(description="MFCC CSV oluşturucu")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Hafif augment (gürültü, speed, pitch). Split-aware: augment sadece train.",
    )
    parser.add_argument(
        "--augment-pos-only",
        action="store_true",
        help="Sadece pozitif örneklere augmentasyon",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="Eski davranış: tek mfcc.csv, train_model kendi böler (augment sızıntı riski)",
    )
    args = parser.parse_args()
    use_augment = args.augment or args.augment_pos_only
    augment_neg = args.augment and not args.augment_pos_only
    split_aware = use_augment and not args.no_split

    # Önce tüm dosyaları topla (orijinal bazında)
    file_groups = []  # (folder, filename, label)
    for folder_name in ["positive", "negative"]:
        folder_path = os.path.join(DATASET_PATH, folder_name)
        label = 1 if folder_name == "positive" else 0
        if not os.path.exists(folder_path):
            continue
        for fn in sorted(os.listdir(folder_path)):
            if fn.lower().endswith(".wav") and "_aug" not in fn:
                file_groups.append((folder_path, fn, label))

    train_set = set()
    if split_aware:
        from sklearn.model_selection import train_test_split
        key_to_label = {f"{p}|{fn}": label for p, fn, label in file_groups}
        uniq_keys = list(key_to_label.keys())
        stratify_labels = [key_to_label[k] for k in uniq_keys]
        try:
            train_keys, _ = train_test_split(
                uniq_keys, test_size=0.2, random_state=42, stratify=stratify_labels
            )
        except Exception:
            train_keys, _ = train_test_split(uniq_keys, test_size=0.2, random_state=42)
        train_set = set(train_keys)

    data_train, data_test = [], []
    original_file_count = 0
    error_count = 0

    for folder_path, file_name, label in file_groups:
        key = f"{folder_path}|{file_name}"
        is_train = key in train_set if split_aware else True
        do_augment = use_augment and (is_train or not split_aware)
        do_augment_pos = do_augment and label == 1
        do_augment_neg = do_augment and label == 0 and augment_neg

        file_path = os.path.join(folder_path, file_name)
        try:
            rows = _process_file(
                file_path, label,
                augment=do_augment_pos or do_augment_neg,
                is_positive=(label == 1),
            )
            target = data_train if (is_train or not split_aware) else data_test
            for i, (feat_list, aug_type) in enumerate(rows):
                suffix = f"_aug{i}" if aug_type != "orig" else ""
                row = [file_name.replace(".wav", f"{suffix}.wav")] + feat_list + [label]
                target.append(row)
            original_file_count += 1
            tag = "[TRAIN]" if (is_train or not split_aware) else "[TEST] "
            aug_str = f" (+{len(rows)-1} aug)" if len(rows) > 1 else ""
            print(f"{tag} {file_name}{aug_str}")
        except Exception as e:
            error_count += 1
            print(f"Hata: {file_name} -> {e}")

    columns = ["filename"] + get_feature_column_names() + ["label"]

    if split_aware and len(data_train) > 0 and len(data_test) > 0:
        df_train = pd.DataFrame(data_train, columns=columns)
        df_test = pd.DataFrame(data_test, columns=columns)
        df_train.to_csv("mfcc_train.csv", index=False, encoding="utf-8")
        df_test.to_csv("mfcc_test.csv", index=False, encoding="utf-8")
        df = pd.concat([df_train, df_test], ignore_index=True)
        print(f"\nmfcc_train.csv: {len(df_train)} satır | mfcc_test.csv: {len(df_test)} satır (augment sadece train)")
    else:
        df = pd.DataFrame(data_train + data_test, columns=columns)
        df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
        print(f"\n{OUTPUT_CSV}: {len(df)} satır")

    n_pos = int((df["label"] == 1).sum())
    n_neg = int((df["label"] == 0).sum())
    ratio = n_neg / n_pos if n_pos > 0 else 0

    print(f"Toplam satır: {len(df)} | Orijinal dosya: {original_file_count}")
    if error_count > 0:
        print(f"Hata alan dosya: {error_count}")
    print(f"Denge: Pozitif={n_pos}, Negatif={n_neg} (oran={ratio:.2f})")
    return df


if __name__ == "__main__":
    main()
