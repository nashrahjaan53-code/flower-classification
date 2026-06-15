# 🌸 Flower Classification — Boosting Models

A machine learning project that classifies flower images into **5 categories** using gradient boosting algorithms, with a **Streamlit dashboard** for visualization and live predictions.

## Flower Classes
| Class | Example |
|-------|---------|
| Daisy | 🌼 |
| Dandelion | 🌻 |
| Rose | 🌹 |
| Sunflower | 🌻 |
| Tulip | 🌷 |

## Models Compared
- **XGBoost** — fast histogram-based gradient boosting
- **LightGBM** — leaf-wise tree growth for efficiency
- **CatBoost** — gradient boosting with built-in categorical support

## Project Structure
```
flower-boosting-classifier/
├── app.py                            # Streamlit dashboard
├── notebook/
│   └── flower_classification.py      # Training & evaluation script
├── data/
│   └── flowers/                      # Image dataset (5 subdirectories)
│       ├── daisy/
│       ├── dandelion/
│       ├── rose/
│       ├── sunflower/
│       └── tulip/
├── model/                            # Generated model artifacts
│   ├── scaler.pkl
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   ├── catboost_model.pkl
│   ├── results_summary.csv
│   ├── roc_curves.png
│   └── confusion_matrices.png
├── requirements.txt
└── README.md
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add flower dataset
Place flower images in `data/flowers/` with one subdirectory per class (daisy, dandelion, rose, sunflower, tulip).

### 3. Train models
```bash
cd notebook
python flower_classification.py
```

### 4. Launch dashboard
```bash
streamlit run app.py
```

## Pipeline
1. **Data Loading** — Images loaded via `ImageDataGenerator`, resized to 64×64, flattened to 12,288-dimensional feature vectors
2. **Preprocessing** — StandardScaler normalization
3. **Training** — Three boosting models trained with tuned hyperparameters
4. **Evaluation** — Accuracy, F1-score, ROC-AUC, confusion matrices, and ROC curves
5. **Prediction** — Upload any flower image via the Streamlit app for instant classification

## Requirements
- Python 3.10+
- TensorFlow (for image loading)
- XGBoost, LightGBM, CatBoost
- Streamlit
- See `requirements.txt` for full list
