# Climate Drought ML

> Official implementation of the paper **"Classifying Drought Severity in Northern Iran Using Machine Learning and Integrated Climate Indices"** published in the *International Journal of Climatology*.

[![Journal](https://img.shields.io/badge/Journal-International%20Journal%20of%20Climatology-blue)](https://rmets.onlinelibrary.wiley.com/journal/10970088)
[![DOI](https://img.shields.io/badge/DOI-10.1002%2Fjoc.70188-success)](https://doi.org/10.1002/joc.70188)
[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Fatemeh-DA/climate-drought-ml/blob/master/LICENSE)

<p align="center">
  <img src="figures/workflow.png" width="900">
</p>
<p align="center"><em>Figure 1. Overview of the proposed drought classification pipeline.</em></p>

---

## Overview

Drought monitoring is essential for agriculture, water resource management, and climate adaptation. This repository provides the official implementation of a machine learning framework for **multi-class drought severity classification** using climate reanalysis data and large-scale climate indices.

The framework combines traditional ensemble learning algorithms with a Transformer-based deep learning model and evaluates their performance using a rigorous time-series evaluation protocol.

The study focuses on three provinces in northern Iran (Golestan, Guilan, and Mazandaran) using ERA5 climate reanalysis data together with the North Atlantic Oscillation (NAO), Southern Oscillation Index (SOI), and Oceanic Niño Index (ONI).

---

## Highlights

- Official implementation accompanying a peer-reviewed publication in the International Journal of Climatology (Q1)
- End-to-end reproducible machine learning pipeline
- ERA5 climate reanalysis integrated with NAO, SOI, and ONI climate indices
- Comparison of classical machine learning and Transformer-based deep learning
- Bayesian hyperparameter optimization using Optuna
- Time-aware model evaluation with chronological train/test split
- Statistical comparison of model performance

---

## Research Contributions

This repository implements a complete machine learning workflow for drought severity classification, including

- climate data preprocessing
- SPI-1 computation
- climate index integration
- feature engineering for tree-based models
- Transformer-based sequence modeling
- Bayesian hyperparameter optimization
- cross-validation and independent testing
- statistical comparison between competing models

This work provides a comprehensive experimental framework for evaluating multiple machine learning approaches for drought severity classification.

---

## Methodology

The workflow consists of the following stages:

1. Climate data preprocessing
2. SPI-1 calculation
3. Integration of large-scale climate indices
4. Feature engineering
5. Hyperparameter optimization
6. Model training
7. Performance evaluation
8. Statistical significance testing

### Climate Variables

- 2 m air temperature
- 2 m dew point temperature
- Total precipitation
- Mean sea level pressure
- 10 m U wind component
- 10 m V wind component
- 10 m wind speed

### Climate Indices

- North Atlantic Oscillation (NAO)
- Southern Oscillation Index (SOI)
- Oceanic Niño Index (ONI)

---

## Models

The repository implements four supervised learning models.

| Model | Description |
|-------|-------------|
| Decision Tree | Baseline interpretable classifier |
| Random Forest | Ensemble tree model |
| AdaBoost | Boosting-based ensemble classifier |
| Transformer | Attention-based deep learning model |

Tree-based models use lagged variables and rolling statistical features, whereas the Transformer operates directly on normalized sequential observations.

Hyperparameters are optimized using Bayesian optimization through **Optuna**.

---

## Repository Structure

```text
.
├── data/
│
├── figures/
│
├── notebooks/
│
├── results/
│
├── src/
│   ├── preprocess.py
│   ├── spi.py
│   ├── feature_engineering.py
│   ├── prepare_training_data.py
│   ├── dt.py
│   ├── rf.py
│   ├── adaboost.py
│   ├── transformer_model.py
│   ├── training_utils.py
├── main.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone ...

cd climate-drought-ml

pip install -r requirements.txt
```

---

## Data

The original datasets are publicly available.

| Dataset | Source |
|----------|--------|
| ERA5 Monthly Climate Data | Copernicus Climate Change Service |
| NAO | NOAA PSL |
| SOI | NOAA PSL |
| ONI | NOAA PSL |


The datasets are publicly available and are therefore not included in this repository. Download instructions are provided in **data/README.md**.

---

## Usage

Run the complete pipeline

```bash
python main.py
```

The workflow performs

- data preprocessing
- SPI calculation
- feature engineering
- model training
- hyperparameter optimization
- evaluation
- generation of figures and metrics

Outputs are written to the `results/` directory.

---

## Experimental Results

Random Forest achieved the best overall performance across all three study regions, demonstrating consistently higher accuracy than the Decision Tree, AdaBoost, and Transformer models.

| Province | Best Accuracy |
|-----------|--------------|
| Golestan | 81.89% |
| Guilan | 81.03% |
| Mazandaran | 77.30% |

The complete evaluation, including precision, recall, F1-score, confusion matrices, and statistical significance tests, is reported in the accompanying paper.

<p align="center">
  <img src="figures/radar_test_all_provinces.png" width="900">
  <p align="center"><em>Figure 2. Comparison of model performance across the three provinces.</em></p>
</p>

---

## Reproducibility

The repository is organized to facilitate reproducible experiments.

The implementation includes

- fixed random seeds
- modular preprocessing
- deterministic feature engineering
- chronological train/test split
- five-fold cross-validation
- automated hyperparameter optimization

Small numerical differences may occur across operating systems, hardware platforms, or library versions.

---

## Citation

If you use this repository in your research, please cite

> Dehghani, F., & Molavi-Arabshahi, M. (2025). *Classifying Drought Severity in Northern Iran Using Machine Learning and Integrated Climate Indices*. International Journal of Climatology. https://doi.org/10.1002/joc.70188

```bibtex
@article{Dehghani2025,
  author  = {Fatemeh Dehghani and Mahboubeh Molavi-Arabshahi},
  title   = {Classifying Drought Severity in Northern Iran Using Machine Learning and Integrated Climate Indices},
  journal = {International Journal of Climatology},
  year    = {2025},
  doi     = {10.1002/joc.70188}
}
```

---

## License

This project is released under the MIT License.

If you find this repository useful, please consider starring it.