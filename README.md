<div align="center">

# ⚡ PowerCo SME Churn: Is It Really About Price?

**BCG X Data Science Job Simulation (Forage): end-to-end churn analysis for a European energy utility**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-data%20wrangling-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-random%20forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Forage](https://img.shields.io/badge/Forage-BCG%20X%20Job%20Simulation-00A651)](https://www.theforage.com/simulations/bcg/data-science-ccdz)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

> **TL;DR:** PowerCo planned a blanket **20% discount** on the belief that its small and medium business (SME) clients leave because of price. The data says otherwise: **price changes carry only ~3%** of the churn model's predictive power, while **margin, consumption and tenure** drive it. A random forest that ranks clients by churn risk finds **~50% of churners in just the riskiest 20% of clients**, so a *targeted* retention offer can protect about half the at-risk margin at a fraction of the cost.

<p align="center">
  <img src="assets/executive_summary.png" alt="One-page executive summary slide presented to the steering committee" width="85%">
</p>

---

## 📌 Table of contents

- [The business problem](#-the-business-problem)
- [Project roadmap](#-project-roadmap)
- [Key findings](#-key-findings)
- [Model performance](#-model-performance)
- [Repository structure](#-repository-structure)
- [Reproducing the analysis](#-reproducing-the-analysis)
- [Tech stack](#-tech-stack)
- [Acknowledgements and disclaimer](#-acknowledgements-and-disclaimer)

---

## 🎯 The business problem

**PowerCo**, a major gas and electricity utility, is losing SME customers in a liberalised market where switching supplier is easy. The Head of the SME division believes the cause is **price sensitivity** and proposes a **20% discount** for clients at risk of leaving.

The BCG X team was asked to test that hypothesis:

| | |
|---|---|
| **Situation** | 9.7% of PowerCo's 14,606 SME clients churned within 3 months, taking **11.7% of the division's net margin** with them |
| **Hypothesis** | Churn is driven by price sensitivity: clients leave when their energy and power prices rise |
| **Question** | Is churn really price-driven, and can we predict *who* will leave so retention spend goes where it pays off? |
| **Data** | Client data (usage, contract dates, margins, channel), monthly 2015 price data (energy and power, three periods) and a churn flag |

**Framing.** To test price sensitivity we need each client's price history, *how* prices changed (size, frequency, timing) and outcomes over the following months. Price sensitivity is then defined operationally, for example as the change in churn probability for a given change in price. The approach: explore the data, engineer price-sensitivity features, train a classifier, and ask whether those features actually drive its predictions.

---

## 🗺️ Project roadmap

The simulation has six modules. Each one maps to a notebook or deliverable in this repo.

| # | Module | Level | Est. time | Deliverable |
|:-:|---|---|:-:|---|
| 1 | Background information | Introductory | 30–60 min | Business context ([above](#-the-business-problem)) |
| 2 | Understand the business and frame the problem | Advanced | 30–60 min | Hypothesis and data requirements ([above](#-the-business-problem)) |
| 3 | Exploratory data analysis and data cleaning | Advanced | 1–2 h | [`Task 2 - eda_starter.ipynb`](Exploratory%20Data%20Analysis%20and%20Data%20Cleaning/Task%202%20-%20eda_starter.ipynb) |
| 4 | Feature engineering | Advanced | 2–3 h | [`Task 3 - feature_engineering.ipynb`](Feature%20Engineering/Task%203%20-%20feature_engineering.ipynb) |
| 5 | Modelling and evaluation | Advanced | 1–2 h | [`Task 4 - modeling_starter.ipynb`](Modeling%20and%20Evaluation/Task%204%20-%20modeling_starter.ipynb) |
| 6 | Insights and recommendations | Intermediate | 1–2 h | [`Executive Summary - PowerCo SME Churn.pdf`](Insights%20and%20Recommendations/Executive%20Summary%20-%20PowerCo%20SME%20Churn.pdf) |

---

## 🔍 Key findings

### 1. Churn is concentrated in newer clients and specific acquisition channels

Clients in their first 3–4 years churn at **12–14%**, roughly twice the rate of clients with 6+ years (**~7%**). The largest sales channel and the largest acquisition campaign both churn at **~12%**, about twice the best-performing campaign.

<p align="center">
  <img src="assets/eda_churn_by_tenure.png" alt="Churn rate by years as a client" width="48%">
  <img src="assets/eda_churn_by_campaign.png" alt="Churn rate by acquisition campaign" width="48%">
</p>

### 2. Price *changes* barely separate churners from loyal clients

Beyond the suggested December-minus-January price difference, I engineered features that describe each client's **price experience** in 2015: the number of price changes, the biggest monthly price jump, any increase at all, recent prices against the yearly average, tariff type, and price compared with clients on the same tariff. Churn rates shift only slightly across these groups.

<p align="center">
  <img src="assets/fe_price_sensitivity.png" alt="Churn rate by tariff type, price increase and price relative to peers" width="95%">
</p>

### 3. The engineered features *measurably* improve prediction

Each feature was checked rather than kept on intuition. The same random forest was trained on the original columns and on the engineered set, with identical 5-fold cross-validation:

| Feature set | Features | ROC-AUC | PR-AUC |
|---|:-:|:-:|:-:|
| Original columns | 50 | 0.693 | 0.275 |
| **Engineered** | **75** | **0.708** (+0.015) | **0.310** (+0.034) |

12 of the model's top 20 features were created in the feature-engineering notebook.

<p align="center">
  <img src="assets/fe_signal_by_group.png" alt="Mutual information and Pearson correlation of features with churn, coloured by feature group" width="85%">
</p>

### 4. Margin, not price change, drives churn

Permutation importance on unseen clients shows **what the model actually relies on**:

| Feature group | Columns | Share of permutation importance |
|---|:-:|:-:|
| 💰 Margin | 3 | **54.8%** |
| ⚡ Consumption | 7 | 23.2% |
| 📅 Tenure and contract dates | 5 | 12.7% |
| 🏷️ Sales channel and campaign | 8 | 6.2% |
| 💶 **Price (changes and variances)** | **35** | **2.9%** |

Price features are the *largest* group but carry the *least* weight. Their high impurity importance is an artefact of having many continuous columns. Price does matter **through margin**, though: clients paying the highest power margin churn at **16%**, against **~7%** for the rest.

<p align="center">
  <img src="assets/model_importance_by_group.png" alt="Impurity versus permutation importance by feature group" width="75%">
</p>

---

## 📈 Model performance

A **random forest** (1,000 trees) was tuned by randomised search with 3-fold cross-validated **PR-AUC** on the training set only, and evaluated once on a stratified 25% hold-out set (3,652 clients, 355 churners).

| Metric | Baseline<br>(always "no churn") | Random forest<br>threshold 0.50 | Random forest<br>threshold 0.29 |
|---|:-:|:-:|:-:|
| Accuracy | 0.903 | 0.909 | 0.852 |
| Precision | 0.000 | 0.657 | 0.293 |
| Recall | 0.000 | 0.124 | **0.372** |
| F1 | 0.000 | 0.209 | **0.328** |
| ROC-AUC | 0.500 | **0.711** | **0.711** |
| PR-AUC | 0.097 | **0.326** | **0.326** |

**Why these metrics?** With only ~10% churners, a model that predicts "nobody churns" already scores **90% accuracy** while catching no one. The evaluation therefore relies on:

- **precision**: how much of the retention budget would be well spent
- **recall**: how many churners would be caught
- **F1**: the balance of the two
- **ROC-AUC and PR-AUC**: ranking quality, independent of the threshold
- **lift**: business value of a targeted campaign

The decision threshold (0.29) was chosen on **out-of-fold training predictions**, never on the test set.

<p align="center">
  <img src="assets/model_roc_pr_curves.png" alt="ROC and precision-recall curves against random guessing" width="90%">
</p>

**Is it good enough?** *As a prioritisation tool, yes. As an individual churn predictor, not yet.*

| Clients contacted (riskiest first) | Share of churners reached | Lift vs. random |
|:-:|:-:|:-:|
| Top 5% | 22.8% | 4.6× |
| Top 10% | 33.2% | 3.3× |
| Top 20% | 48.5% | 2.4× |
| Top 30% | 59.4% | 2.0× |

<p align="center">
  <img src="assets/model_cumulative_gains.png" alt="Cumulative gains chart on the test set" width="55%">
  <img src="assets/model_confusion_thresholds.png" alt="Confusion matrices at threshold 0.5 and 0.29" width="43%">
</p>

Cross-validation over all clients gives the same picture (ROC-AUC **0.705 ± 0.013**, PR-AUC **0.319 ± 0.009**), so the hold-out result is not a lucky split.

---

## 💡 Recommendations

1. **Target, don't blanket.** Offer the retention discount only to the high-risk band flagged by the model. The riskiest 20% hold ~50% of churners and ~47% of the margin at risk.
2. **Use margin as the price lever.** High-margin clients churn most, so a targeted discount for high-margin, at-risk clients addresses the real price effect at a fraction of the cost.
3. **Pilot before rolling out.** Run a 3-month test on the high-risk band against a control group, measure retained margin, then scale.
4. **Improve the model.** Add customer-interaction, complaint and competitor-price data, try gradient-boosted trees, and calibrate probabilities before using them for budgeting.

---

## 🗂️ Repository structure

```text
.
├── Exploratory Data Analysis and Data Cleaning/
│   └── Task 2 - eda_starter.ipynb            # data types, quality checks, distributions, price trends
├── Feature Engineering/
│   └── Task 3 - feature_engineering.ipynb    # 30+ features, redundancy pruning, CV validation
├── Modeling and Evaluation/
│   └── Task 4 - modeling_starter.ipynb       # tuned random forest, metrics, threshold, lift, importance
├── Insights and Recommendations/
│   └── Executive Summary - PowerCo SME Churn.pdf   # one-slide steering-committee abstract
├── assets/                                   # figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

The notebooks are committed **with their outputs**, so every chart and table can be read on GitHub without running anything.

---

## 🔁 Reproducing the analysis

### 1. Get the data

The datasets belong to the Forage simulation and are **not redistributed here** (see [`.gitignore`](.gitignore)). Enrol in the free [BCG X Data Science Job Simulation](https://www.theforage.com/simulations/bcg/data-science-ccdz), download the files, and place them as follows:

| File | Place it in |
|---|---|
| `client_data.csv`, `price_data.csv` | `Exploratory Data Analysis and Data Cleaning/` |
| `clean_data_after_eda.csv` | `Feature Engineering/` |
| `data_for_predictions.csv` (Forage version, used by task 4) | `Modeling and Evaluation/` |

### 2. Set up the environment

```bash
git clone https://github.com/azizulabedinazmi/bcg-x-powerco-churn-prediction.git
cd bcg-x-powerco-churn-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the notebooks in order

```bash
jupyter lab
```

1. `Exploratory Data Analysis and Data Cleaning/Task 2 - eda_starter.ipynb`
2. `Feature Engineering/Task 3 - feature_engineering.ipynb`: reads `price_data.csv` from the EDA folder and writes its own `data_for_predictions.csv`
3. `Modeling and Evaluation/Task 4 - modeling_starter.ipynb`: about 2 minutes. Writes `out_of_sample_data_with_predictions.csv` (client `id`, churn probability, risk band)

All randomness uses a fixed seed (`random_state=42`), so the numbers above reproduce exactly.

---

## 🛠️ Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Data wrangling | pandas, NumPy |
| Visualisation | Matplotlib, seaborn |
| Machine learning | scikit-learn (`RandomForestClassifier`, `RandomizedSearchCV`, `StratifiedKFold`, `permutation_importance`, `mutual_info_classif`) |
| Environment | Jupyter |

---

## 🙏 Acknowledgements and disclaimer

This project was completed as part of the **[BCG X Data Science Job Simulation](https://www.theforage.com/simulations/bcg/data-science-ccdz)** on Forage. PowerCo is a fictional client created for the simulation.

This repository is **not affiliated with or endorsed by BCG or Forage**. It contains only my own analysis and deliverables. The datasets, starter templates and model answers provided by the programme are excluded.

Code is released under the [MIT License](LICENSE).
