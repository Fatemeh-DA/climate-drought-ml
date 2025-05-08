# Drought Classification Using Trea-based and Transformer Models

This repository contains all code, data pipelines, and model training scripts used in the research study for **multi-class drought classification** based on the Standardized Precipitation Index (SPI) using climate and teleconnection data. The models are trained and evaluated on the provinces of **Gilan**, **Golestan**, and **Mazandaran** in northern Iran.

## 🌍 Project Scope

The aim of this project is to classify drought levels into multiple categories using a combination of:
- Monthly climate variables (`u10`, `v10`, `t2m`, `tp`, etc.)
- Global teleconnection indices (NAO, SOI, ONI)
- Feature-engineered and sequential input formats

## 🧠 Models Implemented

- 🌲 **Decision Tree (DT)**
- 🌳 **Random Forest (RF)**
- ⚡ **AdaBoost**
- 🔁 **Transformer-based Classifier**

All models are tuned using [Optuna](https://optuna.org) and evaluated with:
- Accuracy
- F1 Macro / Weighted
- Precision / Recall
- Confusion Matrices
- Statistical significance (t-tests)

## 🗂️ Repository Structure
```
├── data/                       # NetCDF + Index CSVs (NAO, SOI, ONI)
│
├── results/                    # Saved performance metrics and plots
│
├── notebooks/                 # Jupyter notebooks for preprocessing and analysis
│   ├── 01_preprocessing.ipynb      # Bar plots and SPI distribution
│   ├── 02_confusion_matrix.ipynb   # Paper-quality confusion matrix generation
│   └── 03_result.ipynb             # Statistical tests, radar plots
│
├── src/                      # Source code directory
│   ├── dt.py                     # Decision Tree training code
│   ├── rf.py                     # Random Forest training code
│   ├── adaboost.py               # AdaBoost training code
│   ├── transformer_model.py      # Transformer model training code
│   ├── feature_engineering.py    # Lag features, season, etc.
│   ├── prepare_training_data.py  # Sequence builder for Transformer
│   ├── spi.py                    # SPI calculation + classification
│   └── preprocess.py             # Load climate data and merge indices
│
├── main.py                   # Main script to run entire training pipeline
├── README.md                 # Project overview and instructions
├── requirements.txt          # Python dependencies
└── .gitignore                # Files/folders to ignore in version control

```
Install required packages:

```pip install -r requirements.txt```


