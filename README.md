# Cvrie — Supervised & Unsupervised Machine Learning

> **Epitech Tek2 — Artificial Intelligence & Machine Learning (Python)**  
> Exploration, data preprocessing, model training, and evaluation across two distinct machine learning tracks: **Supervised Learning** (image classification) and **Unsupervised Learning** (text clustering).

---

## Project Tracks

### 1. Supervised Learning (`supervised_learning/`)
End-to-end computer vision pipeline built in Python and Jupyter notebooks:
- **Exploration (`01_exploration.ipynb`)**: Dataset inspection, class balance analysis, and image statistics.
- **Preprocessing (`02_preprocessing.ipynb`, `src/prepare_dataset/`)**: Image resizing (`64x64`, `96x96`), normalization, filtering of rejected samples, and automated CSV dataset generation.
- **Modeling & Evaluation (`03_model.ipynb`, `src/evaluate/`)**: Model training, performance metrics, and visual inspection of misclassified/rejected images.

### 2. Unsupervised Learning (`unsupervised_learning/`)
NLP preprocessing and clustering pipeline on patient symptom descriptions (`Student_Dataset.csv`):
- **Preprocessing (`01_preprocessing.ipynb`)**: Text cleaning, normalization, and feature extraction.
- **Clustering (`02_clusters.ipynb`)**: Unsupervised grouping of symptom descriptions and cluster evaluation/visualization.

---

## Project Structure

```text
.
├── supervised_learning/
│   ├── notebooks/
│   │   ├── 01_exploration.ipynb
│   │   ├── 02_preprocessing.ipynb
│   │   └── 03_model.ipynb
│   ├── preprocessing_tests/    # Sample outputs at 64x64 and 96x96
│   └── src/
│       ├── prepare_dataset/    # Dataset & image preprocessing scripts
│       └── evaluate/           # Model evaluation utilities
└── unsupervised_learning/
    ├── data/                   # Input symptom dataset
    └── notebooks/
        ├── 01_preprocessing.ipynb
        └── 02_clusters.ipynb
```

---

## Tech Stack

- **Python 3** & **Jupyter Notebooks**
- **Data & ML**: NumPy, Pandas, Scikit-learn, Matplotlib / OpenCV / Pillow

---

## Credits

Built as an Epitech Tek2 AI project by **Maëva Arroniz** ([@Maeva2630](https://github.com/Maeva2630)) and **Julie Vincent**.
