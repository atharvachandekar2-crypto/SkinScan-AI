# SkinScan AI

A minimal college-level AI/ML project that classifies dermoscopic skin lesion images into the seven **HAM10000** categories using **MobileNetV2** transfer learning and **Streamlit**.

> **Medical Disclaimer:** SkinScan AI is strictly an educational prototype. It is **not** a medical diagnostic tool and cannot replace evaluation by a qualified dermatologist.

## Categories (HAM10000)

- `AKIEC` — Actinic Keratoses and Intraepithelial Carcinoma
- `BCC` — Basal Cell Carcinoma
- `BKL` — Benign Keratosis-like Lesions
- `DF` — Dermatofibroma
- `MEL` — Melanoma
- `NV` — Melanocytic Nevi
- `VASC` — Vascular Lesions

## Project Structure

- `app.py` — Streamlit web interface (image upload, prediction display, 7-class bar chart, educational info, medical disclaimer)
- `train.py` — MobileNetV2 transfer learning script using `HAM10000_metadata.csv` with lesion-level (`lesion_id`) splitting to prevent data leakage
- `predict.py` — Model loading, image preprocessing, prediction helper, and class educational metadata
- `requirements.txt` — Python dependencies

## Setup & Usage

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Add the HAM10000 dataset**

   Download `HAM10000_metadata.csv` and the image folders (`HAM10000_images_part_1`, `HAM10000_images_part_2`) from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) or [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T), and place them inside a `data/` directory:

   ```text
   data/
   ├── HAM10000_metadata.csv
   ├── HAM10000_images_part_1/
   └── HAM10000_images_part_2/
   ```

3. **Train the model**

   ```bash
   python train.py
   ```

   This splits the dataset by `lesion_id` (64% train / 16% validation / 20% test), trains a MobileNetV2 classifier with class balancing, and saves the best model to `model/skinscan_mobilenetv2.keras`.

4. **Run the Streamlit app**

   ```bash
   streamlit run app.py
   ```
