# Supplier Segmentation using K-Means Clustering 🚚

## Project Overview
This project applies **unsupervised machine learning** (K-Means Clustering)
to segment 180,519 real supply chain orders into performance groups,
identifying delivery bottlenecks and loss-making routes.

As a Transport Management and Logistics Engineering student, this project
directly applies data science techniques to solve real logistics problems.

## Dataset
- **Source:** DataCo Smart Supply Chain Dataset — Kaggle
- **Size:** 180,519 orders | 53 features
- **Download:** https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis

## Problem Statement
A logistics company has thousands of daily orders but cannot manually
identify which delivery routes are consistently late or unprofitable.
This project uses K-Means clustering to automatically group routes
by performance - turning 180,519 rows of raw data into 3 clear
business decisions.

## Methodology
1. **EDA** — Explored delivery status, shipping modes, delay distributions
2. **Feature Engineering** — Created `delay_gap` (actual − scheduled days)
3. **Preprocessing** — Selected 6 features, StandardScaler normalization
4. **K-Means Clustering** — Elbow method confirmed K=3, trained model
5. **Visualization** — PCA scatter, heatmap, delay and profit charts
6. **Dashboard** — Interactive Streamlit app for business stakeholders

## Features Used for Clustering
| Feature | Description |
|---|---|
| delay_gap | Actual shipping days − Scheduled days |
| Late_delivery_risk | Binary late flag (0 or 1) |
| Order Item Total | Order value in USD |
| Order Profit Per Order | Profit per order in USD |
| Order Item Discount Rate | Discount rate applied |
| Order Item Quantity | Number of items ordered |

## Results — 3 Supplier Segments

| Cluster | Orders | Avg Delay | Avg Profit | Late Risk |
|---|---|---|---|---|
| ✅ Efficient Routes | 78,184 | -0.74 days (early) | $36.24 | 0% |
| ⚠️ Bottleneck Routes | 95,712 | +1.63 days (late) | $36.78 | 99% |
| ❌ Loss-Making Orders | 6,623 | +0.65 days | -$360.41 | 57% |

## Business Recommendations
- **Efficient Routes** → Expand and use as the company benchmark
- **Bottleneck Routes** → Investigate regions and renegotiate supplier contracts
- **Loss-Making Orders** → Urgent financial review — likely cancelled or returned orders

## Tools & Technologies
- Python 3.x
- Pandas, NumPy
- Scikit-learn (KMeans, PCA, StandardScaler)
- Matplotlib, Seaborn
- Streamlit

## Project Structure
```
SupplierSegmentation/
├── data/                 ← Dataset (download from Kaggle link above)
├── outputs/              ← Generated charts (9 PNG files)
├── main.py               ← EDA + Preprocessing + Clustering + Visualization
├── app.py                ← Streamlit interactive dashboard
├── requirements.txt      ← Python dependencies
└── README.md             ← Project documentation
```

## How to Run

```bash
# Step 1 — Install dependencies
pip install -r requirements.txt

# Step 2 — Download dataset from Kaggle and place in data/ folder

# Step 3 — Run full analysis
python main.py

# Step 4 — Launch interactive dashboard
streamlit run app.py
```

## Key Insights from the Analysis
- Over **53% of all orders** are in the Bottleneck cluster — a major operational problem
- Efficient routes arrive **0.74 days early** on average — proof that fast delivery is achievable
- Loss-Making Orders have the **highest order value ($284)** but worst profit (-$360) — indicating returns or cancellations on expensive items
- Bottleneck and Efficient routes have almost **identical profit** ($36) — meaning speed alone does not affect profitability here

## Author
**Rashmi Chamodya Jayasingha**
BSc Engineering (Hons) Transport Management and Logistics Engineering
Faculty of Engineering,University of Moratuwa, Sri Lanka

---
*This project was built individually to practise unsupervised machine
learning concepts from Andrew Ng's Machine Learning Specialization
(Coursera, completed April 2026) and to apply them within a real
logistics and supply chain context.*