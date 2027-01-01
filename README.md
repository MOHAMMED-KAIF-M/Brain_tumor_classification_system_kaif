# Brain Tumor Classification System

An AI-powered web application that classifies brain MRI scans into four categories: **Glioma**, **Meningioma**, **Pituitary Tumor** and **No Tumor**.

## Features
- Upload an MRI scan and get a classification through a Flask web interface
- CNN / transfer-learning model (`model_best_final_1.h5`)
- Image preprocessing and resizing pipeline (`preprocess.py`, `resize.py`)
- Training and accuracy evaluation scripts (`train.py`, `accuracy.py`)

## Tech Stack
- Python, TensorFlow/Keras, OpenCV, NumPy
- Flask (`app.py`, `templates/`)

## Project Structure
- `train.py` — model training
- `preprocess.py` / `resize.py` — dataset preparation
- `accuracy.py` / `accuracy/` — evaluation
- `app.py` — web application
- `dataset/` — MRI image dataset folders

## Run Locally
```bash
pip install -r requirements.txt
python app.py
```

> Educational project — not a medical diagnostic tool.

---

Built by [Mohammed Kaif M](https://github.com/MOHAMMED-KAIF-M) — AI/ML Engineer | Generative AI Engineer | Python Developer, Bengaluru.
