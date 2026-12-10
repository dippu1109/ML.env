# ML.env

A machine learning playground built with Streamlit, where you can upload your own
dataset (or try a built-in sample) and experiment with multiple ML algorithms —
training, evaluating and visualizing results, all in one place.

🔗 **Live Demo:** [mlandenv.streamlit.app](https://mlandenv.streamlit.app/)

---

## 🚀 Features

- Upload your own CSV, or try a built-in sample dataset for each algorithm
- Dynamic feature/target selection based on the chosen algorithm
- Train/test split with adjustable test size
- Evaluation metrics suited to each task (regression vs classification vs clustering)
- Visualizations: regression line, confusion matrix, decision tree diagram,
  cluster plot with PCA projection, and the elbow method for choosing K
- Download predictions / cluster assignments as CSV
- Predict on new, single data points

## 🧠 Algorithms

| Category       | Algorithm                  | Notes                                   |
|----------------|-----------------------------|-------------------------------------------|
| Regression     | Linear Regression            | Implemented from scratch (no sklearn)    |
| Classification | Logistic Regression          | scikit-learn, with scaling + imputation  |
| Classification | Decision Tree Classifier     | scikit-learn, with tree visualization    |
| Classification | K-Nearest Neighbours (KNN)   | scikit-learn, with scaling + imputation  |
| Clustering     | K-Means Clustering           | scikit-learn, with silhouette + elbow    |

## 📁 Files

- `app.py` — main Streamlit application (algorithm selection + UI for each)
- `linear_regression.py` — from-scratch Linear Regression
- `logistic_regression.py` — Logistic Regression (pipeline: impute → scale → classify)
- `decision_tree.py` — Decision Tree Classifier
- `knn_classifier.py` — K-Nearest Neighbours Classifier
- `kmeans_clustering.py` — K-Means Clustering (pipeline: impute → scale → cluster)
- `sample_data.py` — built-in sample datasets for every algorithm
- `requirements.txt` — project dependencies

## 🧪 How to Run Locally

```bash
git clone https://github.com/dippu1109/ML.env.git
cd ML.env
pip install -r requirements.txt
streamlit run app.py
```

## 🗺️ Roadmap

- Random Forest, DBSCAN, Naive Bayes
- A "Learning Lab" with plain-language explanations of results and
  step-by-step visualizations of how each algorithm works
- Hyperparameter tuning with live validation curves
- Experiment history and a model comparison leaderboard
