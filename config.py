# =========================
# MFCC ve Model Ortak Ayarları
# Eğitim ve canlı tahminde aynı parametreler kullanılmalıdır.
# =========================
#
# NOT: Hoca 2 sn pencere süresi istedi. Eski: 1.2 sn ("Hey Pakize" ~0.5-1 sn)

SAMPLE_RATE = 22050
DURATION = 2.0  # saniye (hoca talebi)
N_MFCC = 20
N_FFT = 2048
HOP_LENGTH = 819
SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION)
