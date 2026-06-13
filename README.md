# Customer Segmentation using Machine Learning

## Overview
End-to-end customer segmentation project using clustering algorithms 
on UCI Online Retail Dataset containing 541,909 real transactions 
from a UK-based online retailer.

## Tools & Libraries
| Tool | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data loading, cleaning, RFM engineering |
| NumPy | Log transformation, math operations |
| Scikit-learn | KMeans, DBSCAN, PCA, StandardScaler |
| Matplotlib | Static visualizations |
| Seaborn | Statistical plots |
| Plotly | Interactive charts |

## Dataset
- **Source:** UCI Online Retail Dataset
- **Link:** https://archive.ics.uci.edu/ml/datasets/Online+Retail
- **Size:** 541,909 transactions → 4,338 unique customers after cleaning

## Methodology
1. Data loading and cleaning
2. Exploratory Data Analysis (EDA)
3. RFM Feature Engineering (Recency, Frequency, Monetary)
4. Log transformation and StandardScaler normalization
5. Elbow method and Silhouette score to find optimal K
6. K-Means and DBSCAN clustering
7. PCA 2D visualization
8. Segment profiling and business recommendations

## Results

### Model Comparison
| Model | Silhouette Score | Davies-Bouldin |
|---|---|---|
| K-Means | 0.337 | 1.01 |
| DBSCAN | 0.05 | 1.404 |

**K-Means outperformed DBSCAN on this dataset**

### Customer Segments Discovered
| Segment | Customers | Avg Recency | Avg Frequency | Avg Monetary |
|---|---|---|---|---|
| Champions | 837 | 18 days | 2.1 | £551 |
| At-Risk | 716 | 12 days | 13.7 | £8,074 |
| Promising | 1,173 | 71 days | 4.1 | £1,802 |
| Hibernating | 1,612 | 182 days | 1.3 | £343 |

### Business Recommendations
- **Champions** → Reward with loyalty perks, ask for reviews
- **At-Risk** → VIP treatment, exclusive offers
- **Promising** → Onboarding campaigns, first purchase incentives
- **Hibernating** → Aggressive re-engagement or remove from list

## Streamlit Dashboard
Interactive web dashboard with 5 pages:
- Overview, EDA, Clusters, Segments, Live Predictor

### Run locally
pip install streamlit
streamlit run app.py

## How to Run
1. Download dataset from UCI link above and place in project folder
2. Install dependencies:
