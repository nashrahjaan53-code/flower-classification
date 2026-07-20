<div align="center">

# 🌸 Flower Classification using Gradient Boosting

Machine learning project for classifying flower images into five categories using state-of-the-art gradient boosting algorithms. The project compares XGBoost, LightGBM, and CatBoost while providing an interactive Streamlit dashboard for visualization and predictions.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-009639?style=for-the-badge)
![CatBoost](https://img.shields.io/badge/CatBoost-FFD700?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

</div>

---

## 📌 Project Overview

Flower image classification is a classic computer vision task used to evaluate machine learning models on image recognition problems.

This project compares three powerful gradient boosting algorithms—XGBoost, LightGBM, and CatBoost—to classify flower images into five different categories. It demonstrates an end-to-end machine learning workflow including preprocessing, model training, evaluation, comparison, and deployment through an interactive Streamlit application.

---

## 🌼 Flower Categories

| Flower | Emoji |
|---------|-------|
| Daisy | 🌼 |
| Dandelion | 🌻 |
| Rose | 🌹 |
| Sunflower | 🌻 |
| Tulip | 🌷 |

---

## 📊 Models Compared

| Model | Purpose |
|--------|---------|
| **XGBoost** | Gradient boosting with optimized performance |
| **LightGBM** | Fast leaf-wise boosting for efficient training |
| **CatBoost** | Gradient boosting with robust handling of categorical features |

---

## ✨ Features

- Multi-class flower classification
- Image preprocessing and normalization
- Model comparison across three boosting algorithms
- Confusion matrix visualization
- ROC curve analysis
- Performance comparison dashboard
- Interactive Streamlit web application

---

## 🛠️ Technologies Used

- Python
- XGBoost
- LightGBM
- CatBoost
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Streamlit

---

## 📁 Project Structure

```text
flower-classification-boosting/
│
├── app.py
├── notebook/
│   └── flower_classification.py
│
├── data/
│   └── flowers/
│       ├── daisy/
│       ├── dandelion/
│       ├── rose/
│       ├── sunflower/
│       └── tulip/
│
├── model/
│   ├── scaler.pkl
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   ├── catboost_model.pkl
│   ├── results_summary.csv
│   ├── roc_curves.png
│   └── confusion_matrices.png
│
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train the Models

```bash
cd notebook
python flower_classification.py
```

### Launch the Dashboard

```bash
streamlit run app.py
```

---

## 📈 Machine Learning Pipeline

- Image loading and preprocessing
- Image resizing and normalization
- Feature extraction
- StandardScaler normalization
- Model training
- Model comparison
- Performance evaluation
- Streamlit deployment

---

## 📊 Model Evaluation

The project evaluates models using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC Curves
- Confusion Matrices

---

## 💼 Applications

- Automated flower identification
- Agricultural AI
- Botanical research
- Smart gardening applications
- Computer vision learning

---

## 🎯 Skills Demonstrated

- Machine Learning
- Multi-Class Classification
- Gradient Boosting
- Computer Vision
- Feature Engineering
- Model Evaluation
- Data Visualization
- Streamlit Deployment

---

## 🚀 Future Improvements

- Convolutional Neural Networks (CNNs)
- Transfer Learning with ResNet/EfficientNet
- Mobile deployment
- Real-time camera classification
- Cloud deployment

---

Built as part of my Machine Learning portfolio to demonstrate image classification using modern gradient boosting algorithms.
