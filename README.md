# LifePulse — Blood Donation Behaviour Analytics

**MSc Data Science dissertation companion | Caroline Micheal Manjari | VIT Chennai**

LifePulse explores the historical UCI Blood Transfusion Service Center benchmark through interactive exploratory analysis, model comparison, interpretability and threshold diagnostics. It is an educational research application, not a clinical decision system or a tool for assessing real donors.

## 🚀 Live Demo

[![Launch LifePulse](https://img.shields.io/badge/Live_Demo-Launch_LifePulse-8B1538?style=for-the-badge&logo=streamlit&logoColor=white)](https://lifepulse-analytics.streamlit.app/)

## Run locally or deploy

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit Community Cloud: select this repository, branch `main`, entry point `app.py`, Python 3.12. The app attempts to load the original UCI dataset automatically. For reliable offline data access, extract `transfusion.data` from the [official UCI dataset](https://archive.ics.uci.edu/dataset/176/blood+transfusion+service+center) and put it in the repository root. No credentials are required.

## Features

- Overview and interactive RFMTC distributions, correlations and summary statistics
- Grouped hold-out and cross-validation comparison of logistic regression, random forest, gradient boosting and RBF SVM
- ROC, precision–recall, Brier scores and reliability plots (probabilistic models only)
- Fictional scenario lab with exact logistic regression log-odds contributions and recency sensitivity
- Historical threshold diagnostics and downloadable aggregate metrics
- Original dissertation and notebook archive, with historical results labelled separately

## Research and methodological distinction

The original dissertation evaluated eleven classifiers and discussed bootstrap augmentation, SMOTE, calibration, SHAP and AutoML. It recommends logistic regression for interpretability (reported test AUC 0.789, Table 9.1). The saved notebook reports different results and resamples 748 records to 16,528 before splitting. Identical observations may cross train/test boundaries. Dissertation sample counts also differ across sections. Historical scores are not represented as verified deployment performance.

The companion app uses the original 748 records, with identical raw feature combinations grouped in both the outer hold-out split and five-fold training CV. Feature engineering follows the notebook: log1p(Monetary), Frequency/max(Time,3), Recency/(Time+1), alongside Recency, Frequency and Time. Scaling is fitted within model pipelines. Fixed model settings, no resampling, no threshold tuning on hold-out and no external validation. The four-model comparison is a new experiment, not a reproduction of all eleven original models. Calibration is evaluated but not fitted. SVM decision scores are not treated as probabilities. Linear explanations are exact log-odds contributions, not SHAP or causal effects.

## Dataset and attribution

Yeh, I. (2008). *Blood Transfusion Service Center* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5GS39. CC BY 4.0. Historical records from Hsin-Chu, Taiwan; target indicates whether a donor donated in March 2007. Monetary is 250 × Frequency in this dataset; it is not an independent measurement or a medical recommendation.

## Original research

- [Dissertation](blood_donation_paper.pdf)
- [Original analysis notebook](blood_donation_notebook.ipynb)

The application is not clinically validated and must not be used to determine eligibility, contact priority or treatment. No real donor records should be entered into the scenario lab.
