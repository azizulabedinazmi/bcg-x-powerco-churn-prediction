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

> 🚧 **Work in progress.** Testing whether SME churn at PowerCo is driven by price sensitivity, as part of the BCG X Data Science Job Simulation on Forage.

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
