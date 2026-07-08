# Climate Drought ML

Official implementation accompanying the paper:

**Classifying Drought Severity in Northern Iran Using Machine Learning and Integrated Climate Indices**

Published in the *International Journal of Climatology*.

---

## Overview

This repository contains the complete machine learning pipeline developed for multi-class drought severity classification using monthly climate variables and large-scale climate indices. The framework combines traditional tree-based machine learning algorithms with a Transformer-based deep learning model to classify drought conditions based on the Standardized Precipitation Index (SPI).

The study focuses on three provinces in northern Iran (Gilan, Golestan, and Mazandaran) using ERA5 climate reanalysis data together with the North Atlantic Oscillation (NAO), Southern Oscillation Index (SOI), and Oceanic Niño Index (ONI).

The repository contains the code used to preprocess the data, generate engineered features, train the models, optimize hyperparameters, and reproduce the evaluation presented in the published paper.

<p align="center">
  <img src="figures/workflow.png" width="900">
</p>

---

## Features

* End-to-end drought classification pipeline
* ERA5 climate data preprocessing
* SPI calculation and drought severity classification
* Integration of NAO, SOI, and ONI climate indices
* Feature engineering using lagged variables and rolling statistics
* Decision Tree, Random Forest, AdaBoost, and Transformer models
* Hyperparameter optimization using Optuna
* Cross-validation and independent test evaluation
* Confusion matrices and publication-quality figures
* Statistical comparison of model performance

---

## Repository Structure

```text
.
├── data/                       # ERA5 climate data, climate indices, and shapefiles
├── notebooks/                  # Analysis and visualization notebooks
├── results/                    # Saved metrics, figures, and confusion matrices
├── src/                        # Source code
│   ├── preprocess.py
│   ├── spi.py
│   ├── feature_engineering.py
│   ├── prepare_training_data.py
│   ├── dt.py
│   ├── rf.py
│   ├── adaboost.py
│   ├── transformer_model.py
│   └── seed.py
├── main.py                     # Runs the complete training pipeline
├── requirements.txt
└── README.md
```

---

## Data

The repository includes:

* ERA5 monthly climate variables
* North Atlantic Oscillation (NAO)
* Southern Oscillation Index (SOI)
* Oceanic Niño Index (ONI)
* Administrative boundaries used for province extraction

Climate variables include:

* 2 m air temperature
* 2 m dew point temperature
* Total precipitation
* Mean sea level pressure
* 10 m U wind component
* 10 m V wind component
* 10 m wind speed

SPI values are calculated from precipitation and subsequently classified into drought severity categories.

---

## Models

The following models are implemented and evaluated:

* Decision Tree
* Random Forest
* AdaBoost
* Transformer

Tree-based models use engineered lagged features and rolling statistics, while the Transformer operates on sequential climate observations.

Hyperparameters are optimized using Optuna.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/climate-drought-ml.git
cd climate-drought-ml
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the complete workflow:

```bash
python main.py
```

The pipeline performs:

1. Climate data preprocessing
2. SPI calculation
3. Climate index integration
4. Feature engineering
5. Model training
6. Hyperparameter optimization
7. Performance evaluation
8. Generation of result files and figures

Outputs are saved in the `results/` directory.

---

## Results

The experimental results reported in the paper show that the Random Forest classifier achieved the strongest overall performance among the evaluated models, outperforming both the individual Decision Tree and AdaBoost classifiers as well as the Transformer-based approach across the study regions.

Detailed evaluation metrics, confusion matrices, and statistical analyses are available in the paper and can be reproduced using this repository.

---

## Reproducibility

This repository is intended to reproduce the methodology presented in the published study.

Random seeds are configured to improve reproducibility. However, small numerical differences may still occur across operating systems, hardware, or library versions, particularly for stochastic optimization and deep learning models.

---

## Citation

If you use this repository in your research, please cite the accompanying paper:

> Dehghani, F., & Molavi-Arabshahi, M. (2026). *Classifying Drought Severity in Northern Iran Using Machine Learning and Integrated Climate Indices*. **International Journal of Climatology**, 46(2), e70188. https://doi.org/10.1002/joc.70188

### BibTeX

```bibtex
@article{Dehghani2026,
  author  = {Dehghani, Fatemeh and Molavi-Arabshahi, Mahboubeh},
  title   = {Classifying Drought Severity in Northern Iran Using Machine Learning and Integrated Climate Indices},
  journal = {International Journal of Climatology},
  year    = {2026},
  volume  = {46},
  number  = {2},
  pages   = {e70188},
  doi     = {10.1002/joc.70188}
}
```


---

## License

This repository is released under the MIT License.

See the `LICENSE` file for details.
