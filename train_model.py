"""
Wake Word "Hey Pakize" Model Eğitimi

Model seçimi: Önce false positive oranı düşük, negative recall yüksek;
sonra positive F1 ve accuracy değerlendirilir. Yanlış pozitifleri
ciddi biçimde düşürmek hedeflenir.

Not: Genel konuşmayı wake word sanma sorunu için konuşma içeren ve
"Hey Paket", "Hey Pazar" gibi fonetik benzeri hard negative örnekler kritiktir.

Kullanım:
  python train_model.py
  python train_model.py --svm
"""
import argparse
import json
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
    f1_score,
)
from sklearn.calibration import CalibratedClassifierCV
import joblib
from config import SAMPLE_RATE, DURATION, N_MFCC, N_FFT, HOP_LENGTH

MFCC_CSV = "mfcc.csv"
BEST_MODEL_PATH = "best_model.pkl"
METADATA_PATH = "model_metadata.json"
SUMMARY_PATH = "training_summary.txt"
TEST_SIZE = 0.2
VAL_SIZE = 0.15  # train'den ayrılacak validation oranı
RANDOM_STATE = 42
# Negatif sınıfa daha fazla ağırlık → "Hey Ahize", "Hey Fazile" gibi benzerleri reddet
NEGATIVE_CLASS_WEIGHT = 1.35


def load_data():
    """
    mfcc_train.csv + mfcc_test.csv (split-aware) veya mfcc.csv yükler.
    Returns: (X_train, X_test, y_train, y_test, mfcc_cols, fn_train, fn_test)
    Split-aware ise X_test/fn_test dolu; değilse None, train_test_split yapılacak.
    """
    has_split = os.path.exists("mfcc_train.csv") and os.path.exists("mfcc_test.csv")
    if has_split:
        df_train = pd.read_csv("mfcc_train.csv")
        df_test = pd.read_csv("mfcc_test.csv")
        mfcc_cols = [c for c in df_train.columns if c.startswith("MFCC_")]
        return (
            df_train[mfcc_cols], df_test[mfcc_cols],
            df_train["label"], df_test["label"],
            mfcc_cols,
            df_train["filename"] if "filename" in df_train.columns else pd.Series(dtype=object),
            df_test["filename"] if "filename" in df_test.columns else pd.Series(dtype=object),
        )
    if not os.path.exists(MFCC_CSV):
        raise FileNotFoundError(f"{MFCC_CSV} bulunamadı. create_mfcc_csv.py çalıştırın.")
    df = pd.read_csv(MFCC_CSV)
    mfcc_cols = [c for c in df.columns if c.startswith("MFCC_")]
    X = df[mfcc_cols]
    y = df["label"]
    filenames = df["filename"] if "filename" in df.columns else None
    return X, None, y, None, mfcc_cols, filenames, None


def get_models(svm_only=False):
    """Negatif ağırlığı yüksek: Hey Ahize/Fazile gibi benzerleri reddet."""
    cw = {0: NEGATIVE_CLASS_WEIGHT, 1: 1.0}
    svm_model = SVC(
        kernel="rbf", probability=True, C=2.0, class_weight=cw, random_state=RANDOM_STATE,
    )
    if svm_only:
        return {"SVM": svm_model}
    return {
        "SVM": svm_model,
        "Logistic Regression": LogisticRegression(
            max_iter=2000, C=0.5, class_weight=cw, random_state=RANDOM_STATE,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=15, class_weight=cw, random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=100,
            learning_rate=0.8,
            random_state=RANDOM_STATE,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=150,
            max_depth=15,
            class_weight=cw,
            random_state=RANDOM_STATE,
        ),
        "MLP (Yapay Sinir Ağı)": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=500,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }


def _compute_metrics(y_test, y_pred, y_proba_pos, model_name):
    """FP, FN, recall, F1 ve diğer metrikleri hesaplar."""
    cm = confusion_matrix(y_test, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = fp = fn = tp = 0
    pos_recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    neg_recall = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
    f1_pos = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    acc = accuracy_score(y_test, y_pred)
    # FP oranı: negatif örneklerden kaçı yanlışlıkla pozitif tahmin edildi
    n_neg = (y_test == 0).sum()
    fp_rate = fp / n_neg if n_neg > 0 else 0
    return {
        "model": model_name,
        "accuracy": acc,
        "positive_recall": float(pos_recall),
        "negative_recall": float(neg_recall),
        "f1_positive": float(f1_pos),
        "false_positive_count": int(fp),
        "false_negative_count": int(fn),
        "fp_rate": float(fp_rate),
        "report": classification_report(y_test, y_pred, digits=4),
        "confusion_matrix": cm.tolist(),
        "y_proba_pos": y_proba_pos,
        "y_test": y_test.values,
        "y_pred": y_pred,
    }


def _selection_score(r):
    """
    Model seçim: 1) düşük FP, 2) yüksek positive recall, 3) F1/accuracy.
    """
    if r["positive_recall"] < 0.05:
        return -1
    fp_penalty = (1.0 - r["fp_rate"]) * 3
    neg_bonus = r["negative_recall"] * 2.0
    pos_recall_bonus = r["positive_recall"] * 2.0
    f1_bonus = r["f1_positive"] * 0.5
    acc_bonus = r["accuracy"] * 0.2
    return fp_penalty + neg_bonus + pos_recall_bonus + f1_bonus + acc_bonus


def main():
    parser = argparse.ArgumentParser(description="Wake Word model eğitimi.")
    parser.add_argument("--svm", action="store_true", help="Sadece SVM kullan")
    args = parser.parse_args()

    print("=" * 50)
    print("Wake Word Model Eğitimi - Hey Pakize")
    print("=" * 50)
    print("Seçim: FP düşük, neg_recall yüksek, sonra F1 ve accuracy")

    loaded = load_data()
    X_train, X_test, y_train, y_test, mfcc_cols, fn_train, fn_test = loaded
    has_split = X_test is not None
    X_val = y_val = fn_val = None
    if not has_split:
        if fn_train is not None:
            X_train, X_test, y_train, y_test, fn_train, fn_test = train_test_split(
                X_train, y_train, fn_train, test_size=TEST_SIZE,
                random_state=RANDOM_STATE, stratify=y_train
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X_train, y_train, test_size=TEST_SIZE,
                random_state=RANDOM_STATE, stratify=y_train
            )
            fn_test = pd.Series([f"sample_{i}" for i in range(len(y_test))], index=y_test.index)
    # Train'dan validation ayır (stratify ile)
    if len(X_train) > 50:
        if fn_train is not None and len(fn_train) == len(X_train):
            X_train, X_val, y_train, y_val, fn_train, fn_val = train_test_split(
                X_train, y_train, fn_train, test_size=VAL_SIZE,
                random_state=RANDOM_STATE, stratify=y_train
            )
        else:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=VAL_SIZE,
                random_state=RANDOM_STATE, stratify=y_train
            )
            fn_val = pd.Series([f"val_{i}" for i in range(len(y_val))], index=y_val.index)
    n_pos = int((y_train == 1).sum()) + int((y_test == 1).sum()) + (int((y_val == 1).sum()) if y_val is not None else 0)
    n_neg = int((y_train == 0).sum()) + int((y_test == 0).sum()) + (int((y_val == 0).sum()) if y_val is not None else 0)
    print(f"\nVeri bölmesi:")
    print(f"  Train:      {len(X_train)} ({len(X_train)/(len(X_train)+len(X_test)+(len(X_val) if X_val is not None else 0))*100:.1f}%)")
    if X_val is not None:
        print(f"  Validation: {len(X_val)} ({len(X_val)/(len(X_train)+len(X_test)+len(X_val))*100:.1f}%)")
    print(f"  Test:       {len(X_test)} ({len(X_test)/(len(X_train)+len(X_test)+(len(X_val) if X_val is not None else 0))*100:.1f}%)")
    print(f"  Toplam:     {len(X_train)+len(X_test)+(len(X_val) if X_val is not None else 0)} | Pozitif: {n_pos}, Negatif: {n_neg} | Feature: {len(mfcc_cols)}")
    if has_split:
        print("  (Split-aware: augment sadece train)")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_val_scaled = scaler.transform(X_val) if X_val is not None else None

    models = get_models(svm_only=args.svm)
    # Negatif örneklere ek ağırlık (Hey Ahize/Fazile reddi)
    sample_w = np.where(y_train.values == 0, NEGATIVE_CLASS_WEIGHT, 1.0)
    results = []
    best_score = -1
    best_name = None
    best_model = None
    best_r = None

    for name, model in models.items():
        try:
            model.fit(X_train_scaled, y_train, sample_weight=sample_w)
        except TypeError:
            model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test_scaled)
            classes = list(model.classes_)
            pos_idx = classes.index(1) if 1 in classes else 0
            y_proba_pos = proba[:, pos_idx]
        else:
            y_proba_pos = np.array([1.0 if p == 1 else 0.0 for p in y_pred])

        r = _compute_metrics(y_test, y_pred, y_proba_pos, name)
        results.append(r)
        score = _selection_score(r)

        print(f"\n{'='*50}\n{name}\n{'='*50}")
        print(f"Accuracy:           {r['accuracy']:.4f}")
        print(f"Positive Recall:    {r['positive_recall']:.4f}")
        print(f"Negative Recall:    {r['negative_recall']:.4f}")
        print(f"False Positive:     {r['false_positive_count']}")
        print(f"False Negative:     {r['false_negative_count']}")
        print(f"FP oranı:           {r['fp_rate']:.4f}")
        print(f"F1 (pozitif):       {r['f1_positive']:.4f}")
        n_neg_total = (y_test == 0).sum()
        fp_from_neg = r["false_positive_count"]
        print(f"Negatif örneklerden yanlışlıkla pozitif: {fp_from_neg}/{n_neg_total}")
        print(f"\nConfusion Matrix:\n{np.array(r['confusion_matrix'])}")
        print(f"\n{r['report']}")

        if score > best_score:
            best_score = score
            best_name = name
            best_model = model
            best_r = r

    if best_model is None:
        raise RuntimeError("Hiçbir model eğitilemedi.")

    # Olasılık kalibrasyonu: model aşırı güvenli (her şeye 0.9) veriyorsa düzeltir
    print("\nOlasılık kalibrasyonu uygulanıyor (isotonic)...")
    calibrated = CalibratedClassifierCV(best_model, method="isotonic", cv=3)
    calibrated.fit(X_train_scaled, y_train)
    best_model = calibrated

    pipeline = {"model": best_model, "scaler": scaler}
    joblib.dump(pipeline, BEST_MODEL_PATH)
    print(f"En iyi model ({best_name}) + kalibrasyon kaydedildi: {BEST_MODEL_PATH}")

    # Kalibre edilmiş olasılıklarla threshold analizi
    proba_cal = best_model.predict_proba(X_test_scaled)
    classes = list(best_model.classes_)
    pos_idx = classes.index(1) if 1 in classes else 0
    y_proba = proba_cal[:, pos_idx]
    best_r["y_proba_pos"] = y_proba

    # Threshold analizi: Test setinde pozitif olasılık dağılımı
    print("\n" + "=" * 50)
    print("THRESHOLD ANALİZİ (kalibre edilmiş olasılıklar)")
    print("=" * 50)
    y_true = best_r["y_test"]
    y_pr = best_r["y_pred"]

    fp_mask = (y_true == 0) & (y_pr == 1)
    fn_mask = (y_true == 1) & (y_pr == 0)
    tp_mask = (y_true == 1) & (y_pr == 1)
    tn_mask = (y_true == 0) & (y_pr == 0)

    if np.any(fp_mask):
        fp_probas = y_proba[fp_mask]
        fp_indices = np.where(fp_mask)[0]
        print(f"Yanlış pozitif örneklerdeki positive_confidence: {fp_probas}")
        print(f"  Min: {fp_probas.min():.4f}, Max: {fp_probas.max():.4f}, Ort: {fp_probas.mean():.4f}")
        print("\n--- YANLIŞ POZİTİF DETAY RAPORU (hangi negatifler pozitif sanıldı) ---")
        fn_test_arr = np.array(fn_test)
        for idx in fp_indices:
            fname = fn_test_arr[idx] if idx < len(fn_test_arr) else f"idx_{idx}"
            print(f"  filename={fname} | true=0 | pred=1 | positive_confidence={y_proba[idx]:.4f}")
    else:
        print("Yanlış pozitif örnek yok.")

    pos_probas = y_proba[y_true == 1]
    neg_probas = y_proba[y_true == 0]
    if len(pos_probas) > 0:
        print(f"Pozitif örneklerde confidence: min={pos_probas.min():.4f}, max={pos_probas.max():.4f}")
    if len(neg_probas) > 0:
        print(f"Negatif örneklerde confidence: min={neg_probas.min():.4f}, max={neg_probas.max():.4f}")

    # Threshold sweep: veriyle seç, denge hedefle
    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    n_neg_th = (y_true == 0).sum()
    n_pos_th = (y_true == 1).sum()
    print("\n--- Threshold sweep (her eşikte pos_recall, neg_recall, FP, FN) ---")
    print(f"{'Th':>5} | {'PosR':>5} | {'NegR':>5} | {'FP':>4} | {'FN':>4}")
    print("-" * 35)
    rows = []
    for th in thresholds:
        y_pred_th = (y_proba >= th).astype(int)
        cm_th = confusion_matrix(y_true, y_pred_th)
        if cm_th.shape == (2, 2):
            tn, fp, fn, tp = cm_th.ravel()
        else:
            tn, fp, fn, tp = 0, 0, n_pos_th, 0
        pos_r = tp / n_pos_th if n_pos_th > 0 else 0
        neg_r = tn / n_neg_th if n_neg_th > 0 else 0
        rows.append((th, pos_r, neg_r, fp, fn))
        print(f"{th:.2f}  | {pos_r:.2f}  | {neg_r:.2f}  | {fp:4d} | {fn:4d}")
    # Denge: FP az, pos_recall en az %10 (gerçek wake word kaçmasın)
    best_threshold = 0.55
    best_score = -1
    for th, pos_r, neg_r, fp, fn in rows:
        if pos_r < 0.08:
            continue
        score = neg_r * 2 + pos_r * 1.5 - fp * 0.12 - fn * 0.05
        if score > best_score:
            best_score = score
            best_threshold = th
    print(f"\nÖnerilen threshold: {best_threshold:.2f} (kullanım senaryosuna göre ayarlayın)")

    config_params = {
        "sample_rate": SAMPLE_RATE,
        "duration": DURATION,
        "n_mfcc": N_MFCC,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
    }
    # Train, Validation, Test metrikleri
    train_acc = val_acc = val_posr = val_negr = None
    y_train_pred = best_model.predict(X_train_scaled)
    train_acc = float(accuracy_score(y_train, y_train_pred))
    if X_val_scaled is not None and y_val is not None:
        y_val_pred = best_model.predict(X_val_scaled)
        val_acc = float(accuracy_score(y_val, y_val_pred))
        val_posr = float(recall_score(y_val, y_val_pred, pos_label=1, zero_division=0))
        val_negr = float(recall_score(y_val, y_val_pred, pos_label=0, zero_division=0))

    metadata = {
        "model_name": best_name,
        "train_accuracy": train_acc,
        "validation_accuracy": val_acc,
        "test_accuracy": float(best_r["accuracy"]),
        "validation_positive_recall": val_posr,
        "validation_negative_recall": val_negr,
        "f1_positive": float(best_r["f1_positive"]),
        "negative_recall": float(best_r["negative_recall"]),
        "default_threshold": best_threshold,
        "mfcc_params": config_params,
        "mfcc_columns": mfcc_cols,
        "feature_dim": len(mfcc_cols),
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"\nMetadata kaydedildi: {METADATA_PATH}")

    # training_summary.txt
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("Wake Word Model Eğitim Özeti\n")
        f.write("=" * 50 + "\n")
        f.write(f"En iyi model:         {best_name}\n\n")
        f.write("VERİ BÖLMESİ:\n")
        f.write(f"  Train:      {len(X_train)} örnek\n")
        if X_val is not None:
            f.write(f"  Validation: {len(X_val)} örnek\n")
        f.write(f"  Test:       {len(X_test)} örnek\n\n")
        f.write("METRİKLER:\n")
        f.write(f"  Train Accuracy:      {train_acc:.4f}\n")
        if val_acc is not None:
            f.write(f"  Validation Accuracy: {val_acc:.4f}\n")
            f.write(f"  Validation Pos Recall: {val_posr:.4f}\n")
            f.write(f"  Validation Neg Recall: {val_negr:.4f}\n")
        f.write(f"  Test Accuracy:       {best_r['accuracy']:.4f}\n")
        f.write(f"  Test Positive Recall: {best_r['positive_recall']:.4f}\n")
        f.write(f"  Test Negative Recall: {best_r['negative_recall']:.4f}\n")
        f.write(f"  Test False Positive:  {best_r['false_positive_count']}\n")
        f.write(f"  Test False Negative:  {best_r['false_negative_count']}\n")
        f.write(f"  Test FP oranı:        {best_r['fp_rate']:.4f}\n")
        f.write(f"  Test F1 (pozitif):    {best_r['f1_positive']:.4f}\n")
        f.write(f"  Önerilen threshold:   {best_threshold:.2f}\n")
        f.write(f"  Feature boyutu:       {len(mfcc_cols)}\n")
        f.write(f"\nConfig: {config_params}\n")
        f.write(f"\nConfusion Matrix:\n{best_r['confusion_matrix']}\n")
        f.write(f"\nClassification Report:\n{best_r['report']}\n")
        if np.any(fp_mask):
            f.write(f"\nYanlış pozitif confidence değerleri: {list(fp_probas)}\n")
            f.write("\nYanlış pozitif detay (filename | true | pred | confidence):\n")
            fn_test_arr = np.array(fn_test)
            for idx in fp_indices:
                fname = fn_test_arr[idx] if idx < len(fn_test_arr) else f"idx_{idx}"
                f.write(f"  {fname} | 0 | 1 | {y_proba[idx]:.4f}\n")
        f.write("\n" + "=" * 50 + "\nTüm modeller:\n")
        for r in results:
            f.write(f"\n--- {r['model']} ---\n")
            f.write(f"Acc: {r['accuracy']:.4f} | PosR: {r['positive_recall']:.4f} | ")
            f.write(f"NegR: {r['negative_recall']:.4f} | FP: {r['false_positive_count']} | ")
            f.write(f"FN: {r['false_negative_count']} | F1: {r['f1_positive']:.4f}\n")
            f.write(f"CM: {r['confusion_matrix']}\n")
            f.write(r["report"])
    print(f"Özet kaydedildi: {SUMMARY_PATH}")

    print("\nEğitim tamamlandı.")


if __name__ == "__main__":
    main()
