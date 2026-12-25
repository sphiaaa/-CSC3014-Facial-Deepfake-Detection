# -CSC3014-Facial-Deepfake-Detection
Assignment submission for the CSC3014 Computer Vision course. Contains code and report.

# Exploring Temporal Modelling Efficacy: A Lightweight Deepfake Video Detection Method for Social Media

CSC3014 Computer Vision, Assignment 2 (Part II)

**Authors:** Chan Shi Teng, Sophia Lee Joon Yi

A lightweight adaptation of Ismail et al. (2021): YOLOv8n-face for face detection, a **frozen** EfficientNet-B0 for per-frame features, and a trainable head (Dense 512 + dropout → Bi-LSTM 128 → sigmoid). It is compared against a no-LSTM baseline (average of the frame features) to test whether temporal modelling helps.

## Repository contents

| File | What it is |
|---|---|
| `CSC3014_Computer_Vision_Assignment_2.ipynb` | Full notebook: preprocessing, feature extraction, training, evaluation |
| `report/CSC3014_CV_Assignment_2_Report.pdf` | The IEEE Access-style report |

The feature .zip file is **not** included due to size limitations.

## Pipeline

1. **Splits:** official FaceForensics++ train/val/test split lists (by source video, so no identity appears in two splits).
2. **Face extraction:** 16 evenly spaced frames per video, largest face detected with YOLOv8n-face, 30% margin, resized to 224×224, saved as PNG.
3. **Features:** frozen ImageNet EfficientNet-B0 (timm), 1280-d per frame, saved as one `.npy` per video (16 × 1280).
4. **Head training:** Adam (lr 1e-4), binary cross-entropy, batch size 32, up to 50 epochs, early stopping on validation AUC.
5. **Threshold:** chosen on the validation set with Youden's J, then fixed for all tests.
6. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, EER, confusion matrices.

| Split | Dataset | Videos |
|---|---|---|
| Train | FF++ c23 (Deepfakes + FaceSwap + originals) | 1440 (720 real / 720 fake) |
| Validation | FF++ c23 | 280 |
| Test (in-domain) | FF++ c23 | 280 |
| Test (compression) | FF++ c40 | 50 |
| Test (cross-dataset) | Celeb-DF v2 (balanced subset of the official test list) | 356 (178 / 178) |

## Results

| Test set | Model | Accuracy | AUC | EER |
|---|---|---|---|---|
| FF++ c23 (in-domain) | Bi-LSTM | 0.7000 | 0.7499 | 0.2964 |
| FF++ c23 (in-domain) | No LSTM | 0.7143 | 0.7555 | 0.2893 |
| FF++ c40 (compressed) | Bi-LSTM | 0.5800 | 0.5568 | 0.4800 |
| FF++ c40 (compressed) | No LSTM | 0.5800 | 0.5984 | 0.4000 |
| Celeb-DF (cross-dataset) | Bi-LSTM | 0.4663 | 0.4851 | 0.4860 |
| Celeb-DF (cross-dataset) | No LSTM | 0.4803 | 0.4900 | 0.4916 |

The Bi-LSTM gave no benefit over the baseline, and both models drop sharply under compression and on Celeb-DF. The c40 and Celeb-DF test sets are small, so treat differences between models as indicative only. See the report for the full analysis and limitations.

## How to run

The notebook was run on Google Colab.

1. Open the notebook in Colab (GPU runtime recommended for face detection and feature extraction).
2. Run the cells in order. The first part downloads the datasets with `kagglehub` (a Kaggle account may be required), extracts faces and computes features. This is the slow step.
3. The feature cell writes `features_b0.zip`. The training part (TensorFlow/Keras) loads that zip, so it can be run separately: upload the zip and set `ZIP_PATH` in the "Load the cached features" cell.
4. Results are saved to `/content/results` (CSV and the two `.keras` models).

Install the dependencies with `pip install -r requirements.txt` if running outside Colab.

## Data
Due to computational and storage constraints, the original datasets were not used. Instead, data was obtained from Kaggle under these links:
- FaceForensics++ (c23): https://github.com/ondyari/faceforensics / https://www.kaggle.com/datasets/xdxd003/ff-c23
- FaceForensics++ (c40): https://www.kaggle.com/datasets/abbasaliyev/ffpp-core-c40-faces-f64/data
- Celeb DF (v2): https://github.com/yuezunli/celeb-deepfakeforensics / https://www.kaggle.com/datasets/reubensuju/celeb-df-v2

###Original Datasets
- FaceForensics++ (c23, c40): https://github.com/ondyari/FaceForensics
- Celeb-DF v2: https://github.com/yuezunli/celeb-deepfakeforensics
- YOLOv8n-face weights (community-trained): https://github.com/akanametov/yolo-face

