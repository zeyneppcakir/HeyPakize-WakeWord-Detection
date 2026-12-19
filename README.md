# 🎙️ Hey Pakize - Wake Word Detection

A machine learning-based wake word detection system designed to recognize the Turkish activation phrase "Hey Pakize" using audio signal processing and binary classification.

The project combines audio feature extraction, machine learning model comparison, performance evaluation, and an interactive desktop application.

## 🚀 Features

- Turkish wake word detection
- Microphone-based audio recording
- Single-shot testing and continuous listening
- Adjustable detection threshold
- Prediction confidence visualization
- Detection history tracking
- Comparison of eight machine learning algorithms
- MFCC-based audio feature extraction
- PCA-based feature analysis

## 🛠️ Technologies Used

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)

- Librosa
- SoundDevice
- SoundFile
- CustomTkinter
- Joblib

## 🧠 Machine Learning Pipeline

1. Audio data collection
2. Audio preprocessing
3. MFCC feature extraction
4. Feature analysis and visualization
5. Model training and validation
6. Model performance comparison
7. Microphone-based prediction

## 🎵 Audio Feature Extraction

| Parameter | Value |
|---|---:|
| Sample Rate | 22,050 Hz |
| Audio Duration | 2 seconds |
| MFCC Coefficients | 20 |
| FFT Size | 2048 |
| Hop Length | 819 |
| Feature Vector Size | 240 |

The feature extraction pipeline includes MFCC statistics, delta and delta-delta features, and temporal segment-based features.

## 📂 Dataset Distribution

| Dataset | Samples |
|---|---:|
| Training | 671 |
| Validation | 119 |
| Testing | 75 |
| Total | 865 |

## 📊 Model Performance

Eight machine learning algorithms were evaluated.

| Model | Test Accuracy | Positive F1-Score |
|---|---:|---:|
| SVM | 68.00% | 0.5000 |
| Logistic Regression | 64.00% | 0.5091 |
| Gradient Boosting | 62.67% | 0.5333 |
| MLP | 58.67% | 0.5079 |
| Random Forest | 57.33% | 0.5789 |
| Extra Trees | 57.33% | 0.4667 |
| KNN | 52.00% | 0.4857 |
| AdaBoost | 50.67% | 0.4127 |

SVM achieved the highest test accuracy among the evaluated models.

### Selected Model: Support Vector Machine (SVM)

| Metric | Result |
|---|---:|
| Training Accuracy | 91.80% |
| Validation Accuracy | 80.67% |
| Test Accuracy | 68.00% |
| Positive Recall | 48.00% |
| Negative Recall | 78.00% |
| Positive F1-Score | 0.50 |

### Confusion Matrix

| Actual / Predicted | Non-Wake Word | Wake Word |
|---|---:|---:|
| Non-Wake Word | 39 | 11 |
| Wake Word | 13 | 12 |

## 📈 Feature Analysis

Principal Component Analysis (PCA) was used to visualize the extracted audio features.

![PCA Feature Analysis](feature_analysis_pca_combined.png)

## 🖥️ Desktop Application

The desktop interface was developed using CustomTkinter and supports microphone-based wake word detection with an adjustable confidence threshold.

### Wake Word Detection

![Wake Word Detection](app_screenshot.png)

### Detection History

![Detection History](detection_history.png)

## 📁 Project Structure

```text
HeyPakize-WakeWord-Detection/
├── analyze_features.py
├── arayuz.py
├── audit_positive_quality.py
├── config.py
├── create_mfcc_csv.py
├── feature_utils.py
├── train_model.py
├── test_phrases.py
├── model_metadata.json
├── requirements.txt
├── app_screenshot.png
├── detection_history.png
├── feature_analysis_pca_combined.png
└── README.md
```

## ⚙️ Installation

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

To launch the desktop application:

```bash
python arayuz.py
```

A compatible trained model file (`best_model.pkl`) is required to run the application.

The original audio dataset and trained model are not included in this repository.

## 🔬 Limitations and Future Improvements

This project is an experimental wake word detection prototype.

The difference between training and test performance indicates that model generalization requires further improvement.

Future development opportunities include:

- Increasing dataset size and speaker diversity
- Audio data augmentation
- Improving noise robustness
- Reducing false positive and false negative predictions
- Optimizing the detection threshold
- Exploring CNN-based audio classification
- Evaluating performance on unseen speakers

## 🎓 Project Purpose

This project was developed for educational and experimental purposes to explore machine learning, audio signal processing, feature engineering, and interactive AI applications.