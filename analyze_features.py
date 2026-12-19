"""
Feature dağılım analizi — PCA ve t-SNE ile 2D görselleştirme.
Pozitif ve negatif örneklerin feature uzayında ayrışıp ayrışmadığını gösterir.
İki sınıf üst üste biniyorsa model ayrım yapmakta zorlanır.

Kullanım: python analyze_features.py
Gerekli: pip install matplotlib scikit-learn
"""
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MFCC_CSV = "mfcc.csv"
OUTPUT_PCA = "feature_analysis_pca.png"
OUTPUT_TSNE = "feature_analysis_tsne.png"


def main():
    if not os.path.exists(MFCC_CSV):
        print(f"{MFCC_CSV} bulunamadı. Önce create_mfcc_csv.py çalıştırın.")
        return

    df = pd.read_csv(MFCC_CSV)
    mfcc_cols = [c for c in df.columns if c.startswith("MFCC_")]
    X = df[mfcc_cols].values
    y = df["label"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"PCA: varyans oranı = {pca.explained_variance_ratio_}")

    # t-SNE (örnek sayısı fazlaysa subsample)
    n_samples = len(X)
    if n_samples > 500:
        idx = np.random.RandomState(42).choice(n_samples, 500, replace=False)
        X_tsne_in = X_scaled[idx]
        y_tsne = y[idx]
    else:
        X_tsne_in = X_scaled
        y_tsne = y
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X_tsne_in) - 1))
    X_tsne = tsne.fit_transform(X_tsne_in)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, X_2d, title, y_plot in [
        (axes[0], X_pca, "PCA", y),
        (axes[1], X_tsne, "t-SNE", y_tsne),
    ]:
        pos = X_2d[y_plot == 1]
        neg = X_2d[y_plot == 0]
        ax.scatter(neg[:, 0], neg[:, 1], c="blue", alpha=0.5, s=20, label="Negatif")
        ax.scatter(pos[:, 0], pos[:, 1], c="red", alpha=0.5, s=20, label="Pozitif")
        ax.set_title(title)
        ax.legend()
        ax.set_xlabel("Bileşen 1")
        ax.set_ylabel("Bileşen 2")
    plt.suptitle("Wake Word Feature Dağılımı — Sınıflar ayrışıyorsa model ayırt edebilir")
    plt.tight_layout()
    combined_path = OUTPUT_PCA.replace(".png", "_combined.png")
    plt.savefig(combined_path, dpi=120)
    plt.close(fig)
    print(f"Görsel kaydedildi: {combined_path}")

    # Ayrı ayrı da kaydet
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    ax1.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], c="blue", alpha=0.5, s=20, label="Negatif")
    ax1.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], c="red", alpha=0.5, s=20, label="Pozitif")
    ax1.set_title("PCA")
    ax1.legend()
    plt.savefig(OUTPUT_PCA, dpi=120)
    plt.close()

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    ax2.scatter(X_tsne[y_tsne == 0, 0], X_tsne[y_tsne == 0, 1], c="blue", alpha=0.5, s=20, label="Negatif")
    ax2.scatter(X_tsne[y_tsne == 1, 0], X_tsne[y_tsne == 1, 1], c="red", alpha=0.5, s=20, label="Pozitif")
    ax2.set_title("t-SNE")
    ax2.legend()
    plt.savefig(OUTPUT_TSNE, dpi=120)
    plt.close()

    print("Analiz tamamlandı.")


if __name__ == "__main__":
    main()
