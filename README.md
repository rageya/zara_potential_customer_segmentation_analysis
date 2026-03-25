# 🛍️ Customer Segmentation for Zara
### Comparative Analysis of ML Classification Models

> **Mini Project | KIIT-DU — School of Computer Engineering**
> Submitted by: **Rageya Singh Raghuvanshi** | Roll No.: 2305150

---

## 📌 Overview

This project builds a **machine learning pipeline** to segment Zara's customers into four behaviorally distinct groups using transactional data from the H&M Group dataset (31M+ records). Five classification algorithms are trained, evaluated, and compared to determine the best model for production deployment.

---

## 🎯 Problem Statement

In the fast-fashion industry, a one-size-fits-all marketing approach is inefficient. This project addresses:

- **Customer Diversity** — 1.3M+ customers with vastly different behaviors
- **Resource Optimization** — Strategic allocation of marketing budgets
- **Churn Prevention** — Early identification of at-risk customers
- **Personalization** — Enabling tailored marketing campaigns
- **Model Selection** — Empirically choosing the best ML algorithm

---

## 👥 Customer Segments

| Segment | Count | Description |
|---|---|---|
| 🔵 **Loyal Regular** | 340,570 | High-frequency, long-tenure, consistent purchasers |
| 🟢 **Explorer** | 340,570 | Diverse shoppers with moderate purchase frequency |
| 🟠 **Recent Buyer** | 340,570 | Newly engaged or reactivated customers |
| 🔴 **Occasional** | 340,571 | Sporadic, low-engagement shoppers |

---

## 📁 Project Structure

```
zara-customer-segmentation/
│
├── data/
│   ├── transactions_train.csv      # 31.8M transaction records
│   └── customers.csv               # 1.37M customer profiles
│
├── outputs/
│   ├── segment_distribution.png    # Bar chart of segment counts
│   ├── correlation_heatmap.png     # Feature correlation matrix
│   ├── model_comparison.png        # Train vs test accuracy chart
│   └── confusion_matrix_dt.png     # Decision Tree confusion matrix
│
├── zara_segmentation.ipynb         # Main Jupyter Notebook
├── Zara_Customer_Segmentation_Report.pdf
└── README.md
```

---

## 🔧 Tech Stack

| Library | Version | Purpose |
|---|---|---|
| `pandas` | ≥ 1.5 | Data loading, groupby, merging |
| `numpy` | ≥ 1.23 | Array operations, log transforms |
| `matplotlib` | ≥ 3.6 | Bar charts, model comparison plots |
| `seaborn` | ≥ 0.12 | Correlation heatmaps |
| `scikit-learn` | ≥ 1.1 | Models, scaling, evaluation metrics |

---

## 🗂️ Dataset

- **Source:** [H&M Personalized Fashion Recommendations — Kaggle (2022)](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
- **Transactions:** 31,788,324 rows × 5 columns
- **Customers:** 1,371,980 rows × 7 columns
- **Key columns:** `t_dat`, `customer_id`, `article_id`, `price`, `age`

> ⚠️ **Note:** The dataset files are large and not included in this repo. Download from Kaggle and place CSVs inside the `data/` folder before running the notebook.

---

## ⚙️ Feature Engineering

Raw transactions are aggregated per customer into behavioral features:

| Feature | Description |
|---|---|
| `num_orders` | Total number of purchases |
| `total_spent` | Cumulative spend |
| `avg_order_value` | Mean spend per transaction |
| `num_products` | Count of unique articles purchased |
| `num_active_days` | Distinct shopping days |
| `days_since_last` | Recency — days since last purchase |
| `customer_age_days` | Tenure — days since first purchase |
| `days_active_span` | Window between first and last purchase |
| `shopping_regularity` | Active days ÷ active span |
| `orders_per_day` | Purchase rate normalized by tenure |
| `spend_cv` | Coefficient of variation of spending |

### Segment Label Generation

Labels are assigned via a **behavioural scoring system** — each customer is ranked into quartiles across 4 dimensions (span, regularity, product diversity, recency) and the ranks are summed into a composite score, which is then split into 4 equal groups.

---

## 🤖 Models Trained

| Model | Key Hyperparameters |
|---|---|
| Logistic Regression | `max_iter=2000`, `C=10.0` |
| Decision Tree | `max_depth=12` |
| K-Nearest Neighbors | `n_neighbors=3` |
| Naive Bayes | `GaussianNB` (default) |
| Linear SVM | `max_iter=3000`, `C=1.0` |

**Training setup:** 30,000-customer stratified sample → 80/20 train-test split → `StandardScaler` normalization (fitted on train only).

---

## 📊 Results

| Model | Train Acc | Test Acc | Overfit Gap |
|---|---|---|---|
| Logistic Regression | 71.42% | 70.92% | 0.50% |
| **✅ Decision Tree** | **83.75%** | **76.55%** | **7.20%** |
| K-Nearest Neighbors | 84.35% | 72.05% | 12.30% |
| Naive Bayes | 66.65% | 66.87% | −0.22% |
| Linear SVM | 69.23% | 68.88% | 0.35% |

### Best Model — Decision Tree (Segment-Level Performance)

| Segment | Precision | Recall | F1-Score |
|---|---|---|---|
| Loyal Regular | 0.91 | 0.93 | **0.92** |
| Explorer | 0.81 | 0.80 | 0.80 |
| Recent Buyer | 0.69 | 0.48 | 0.57 |
| Occasional | 0.66 | 0.86 | 0.75 |

---

## 🚀 How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/zara-customer-segmentation.git
cd zara-customer-segmentation
```

### 2. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 3. Download the Dataset
Download from [Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) and place inside `data/`:
```
data/
├── transactions_train.csv
└── customers.csv
```

### 4. Run the Notebook
```bash
jupyter notebook zara_segmentation.ipynb
```
Run all cells in order (Cell 1 → End).

---

## 💡 Key Findings

- **Decision Tree** is the recommended model — best test accuracy (76.55%) with transparent, interpretable rules
- **Loyal Regular** customers are the most predictable (93% recall) — ideal targets for retention programs
- **Recent Buyers** are the hardest to classify (48% recall) — need dedicated nurturing campaigns
- **Recency** (`days_since_last`) is the most critical predictor for segment membership
- High correlation (0.85) exists between `num_active_days` and `num_products`

---

## 🔮 Future Work

- [ ] Ensemble methods (Random Forest, Gradient Boosting)
- [ ] Additional features: product category preferences, seasonal patterns
- [ ] Deep learning for raw sequence modeling
- [ ] Real-time streaming segmentation pipeline
- [ ] SHAP/LIME for instance-level explainability
- [ ] A/B testing framework to measure marketing impact

---

## 📄 License

This project is for academic purposes only. Dataset is owned by H&M Group and governed by Kaggle competition terms.

---

## 🙏 Acknowledgements

- **H&M Group** for the dataset via Kaggle
- **KIIT-DU** — School of Computer Engineering
- scikit-learn, pandas, and the open-source ML community
