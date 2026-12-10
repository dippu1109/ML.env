import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree

import ui
from catalog import ALGORITHMS, CATEGORIES
from decision_tree import DecisionTreeModel
from kmeans_clustering import KMeansClustering, elbow_curve, pca_2d, silhouette
from knn_classifier import KNNModel
from linear_regression import LinearRegression
from logistic_regression import LogisticRegressionModel
from sample_data import classification_sample, clustering_sample, regression_sample

st.set_page_config(page_title="ML.env", page_icon="🧠", layout="wide")
ui.setup()

SAMPLES = {
    "Regression": {"Study hours vs exam score": regression_sample},
    "Classification": {
        "Iris flowers (3 classes)": lambda: classification_sample("Iris (3 classes)"),
        "Breast cancer (2 classes)": lambda: classification_sample("Breast Cancer (2 classes)"),
    },
    "Clustering": {"Customer segments (synthetic)": clustering_sample},
}


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown("### 🧠 ML.env")
    st.caption("Explore. Experiment. Evolve.")
    st.divider()
    category = st.radio("Task", list(CATEGORIES), key="nav_category")
    st.caption(CATEGORIES[category])
    names = [n for n, m in ALGORITHMS.items() if m["category"] == category]
    algo = st.radio(
        "Algorithm",
        names,
        format_func=lambda n: f"{ALGORITHMS[n]['icon']}  {n}",
        key=f"nav_algo_{category}",
    )
    st.divider()
    st.caption("Built with scikit-learn and Streamlit.")
    st.markdown("[View source on GitHub](https://github.com/dippu1109/ML.env)")


# ---------------------------------------------------------------- header

meta = ALGORITHMS[algo]
ui.hero(algo, meta["icon"], meta["summary"],
        [(category, True), (meta["difficulty"], False)])

with st.expander("📖 How it works"):
    st.markdown(f"**The idea.** {meta['how']}")
    if meta["formula"]:
        st.latex(meta["formula"])
    left, right = st.columns(2)
    left.markdown(f"**Best for**  \n{meta['best_for']}")
    right.markdown(f"**Watch out for**  \n{meta['watch_out']}")

tab_data, tab_config, tab_results = st.tabs(
    ["1 · Data", "2 · Configure & train", "3 · Results"])


# ---------------------------------------------------------------- helpers

def data_panel(category):
    options = ["Sample dataset", "Upload CSV"]
    if category == "Regression":
        options.append("Type in values")
    source = st.radio("Where is your data from?", options, horizontal=True,
                      key=f"src_{category}")

    df = None
    if source == "Sample dataset":
        samples = SAMPLES[category]
        name = st.selectbox("Choose a sample dataset", list(samples),
                            key=f"sample_{category}")
        df = samples[name]()
    elif source == "Upload CSV":
        upload = st.file_uploader("Upload a CSV file (max 50 MB)", type=["csv"],
                                  key=f"upload_{category}")
        if upload is not None:
            try:
                df = pd.read_csv(upload)
            except Exception:
                st.error("Couldn't read that file. Make sure it is a valid CSV.")
                return None
    else:
        seed_rows = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6],
                                  "y": [2.1, 3.9, 6.2, 7.8, 10.1, 12.2]})
        edited = st.data_editor(seed_rows, num_rows="dynamic", hide_index=True,
                                key="typed_values")
        df = edited.dropna()

    if df is None or df.empty:
        ui.empty_state("📂", "No data yet",
                       "Upload a CSV, pick a sample, or type in values to get started.")
        return None

    ui.metrics([
        ("Rows", f"{len(df):,}"),
        ("Columns", f"{df.shape[1]}"),
        ("Numeric columns", f"{df.select_dtypes(include='number').shape[1]}"),
        ("Missing cells", f"{int(df.isna().sum().sum()):,}"),
    ])
    st.dataframe(df.head(10), hide_index=True)
    return df


def algorithm_controls(algo):
    if algo == "Logistic Regression":
        c = st.select_slider(
            "Regularization strength (C)", options=[0.01, 0.1, 1.0, 10.0, 100.0],
            value=1.0, key=f"C_{algo}",
            help="Smaller C means stronger regularization: a simpler model that is "
                 "less likely to overfit.")
        return {"C": c}
    if algo == "Decision Tree Classifier":
        c1, c2 = st.columns(2)
        return {
            "max_depth": c1.slider(
                "Max depth", 1, 10, 3, key=f"md_{algo}",
                help="How many questions the tree can ask in a row. Deeper means more "
                     "detailed and a higher risk of overfitting."),
            "min_samples_split": c2.slider(
                "Min samples to split", 2, 20, 2, key=f"mss_{algo}",
                help="A branch needs at least this many rows before it can split again."),
        }
    if algo == "K-Nearest Neighbours (KNN)":
        return {"k": st.slider(
            "Number of neighbours (k)", 1, 25, 5, key=f"k_{algo}",
            help="How many nearby training points vote on each prediction.")}
    if algo == "K-Means Clustering":
        return {"n_clusters": st.slider(
            "Number of clusters (K)", 2, 10, 3, key=f"K_{algo}",
            help="How many groups to split the data into.")}
    return {}


def build_classifier(algo, params, n_train):
    if algo == "Logistic Regression":
        return LogisticRegressionModel(C=params["C"])
    if algo == "Decision Tree Classifier":
        return DecisionTreeModel(max_depth=params["max_depth"],
                                 min_samples_split=params["min_samples_split"])
    if algo == "K-Nearest Neighbours (KNN)":
        return KNNModel(n_neighbors=min(params["k"], n_train))
    raise ValueError(f"Unknown algorithm: {algo}")


def train_linear(df, x_col, y_col, test_size, seed):
    data = df[[x_col, y_col]].dropna()
    if len(data) < 4:
        raise ValueError("Linear Regression needs at least 4 complete rows.")
    x = data[x_col].to_numpy(float)
    y = data[y_col].to_numpy(float)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=test_size, random_state=seed)
    model = LinearRegression()
    model.fit(x_tr, y_tr)  # raises a clear ValueError if X is constant
    pred = model.predict(x_te)
    err = pred - y_te
    return {
        "category": "Regression", "model": model, "features": [x_col],
        "x_col": x_col, "y_col": y_col, "x": x, "y": y,
        "y_test": y_te, "pred": pred, "n_train": len(x_tr),
        "metrics": {
            "R²": model.r2_score(x_te, y_te),
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
        },
    }


def train_classifier(algo, df, features, target, params, test_size, seed):
    data = df[features + [target]].dropna(subset=[target])
    X, y = data[features], data[target]
    n_classes = y.nunique()
    if n_classes < 2:
        raise ValueError("The target column needs at least two different values.")
    if n_classes > 20:
        raise ValueError(
            f"The target has {n_classes} distinct values, so it looks continuous. "
            "Choose a category column, or switch to Regression.")
    if y.value_counts().min() < 2:
        raise ValueError("Each class needs at least 2 rows to split the data.")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)
    model = build_classifier(algo, params, len(X_tr))
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)
    return {
        "category": "Classification", "algo": algo, "model": model,
        "features": features, "target": target, "params": params,
        "classes": list(model.classes_), "X_test": X_te, "y_test": y_te, "pred": pred,
        "cm": confusion_matrix(y_te, pred, labels=list(model.classes_)),
        "train_acc": accuracy_score(y_tr, model.predict(X_tr)),
        "baseline": y_te.value_counts(normalize=True).max(),
        "defaults": X.median().fillna(0.0).to_dict(),
        "n_train": len(X_tr),
        "metrics": {
            "Accuracy": acc,
            "Precision": precision_score(y_te, pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_te, pred, average="weighted", zero_division=0),
            "F1-score": f1_score(y_te, pred, average="weighted", zero_division=0),
        },
    }


def train_clustering(df, features, k):
    X_raw = df[features]
    if len(X_raw.dropna(how="all")) < k:
        raise ValueError("You need at least as many rows as clusters.")
    values = X_raw.to_numpy(float)
    model = KMeansClustering(n_clusters=k)
    model.fit(values)
    labels = model.predict(values)
    Xs = model.transform_scaled(values)
    ks, inertias = elbow_curve(Xs)
    pts, cents = pca_2d(Xs, model.cluster_centers_)
    return {
        "category": "Clustering", "model": model, "features": features, "k": k,
        "labels": labels, "X_raw": X_raw, "silhouette": silhouette(Xs, labels),
        "inertia": model.inertia_, "ks": ks, "inertias": inertias,
        "pts": pts, "cents": cents,
        "sizes": np.bincount(labels, minlength=k),
        "profile": X_raw.assign(Cluster=labels).groupby("Cluster").mean(),
        "defaults": X_raw.median().fillna(0.0).to_dict(),
    }


def configure_and_train(category, algo, df):
    numeric = df.select_dtypes(include="number").columns.tolist()
    all_cols = df.columns.tolist()
    # Widget keys include a fingerprint of the columns, so choices made for one
    # dataset reset automatically when a different dataset is loaded.
    sfx = hashlib.md5("|".join(map(str, all_cols)).encode()).hexdigest()[:8]

    if category == "Regression":
        if len(numeric) < 2:
            ui.note("warn", "Regression needs at least two numeric columns.")
            return
        c1, c2 = st.columns(2)
        x_col = c1.selectbox("Feature (X)", numeric, key=f"x_{algo}_{sfx}")
        y_col = c2.selectbox("Target (Y)", [c for c in numeric if c != x_col],
                             key=f"y_{algo}_{sfx}")
        features, target = [x_col], y_col
    elif category == "Classification":
        target = st.selectbox("Target column (what to predict)", all_cols,
                              index=len(all_cols) - 1, key=f"t_{algo}_{sfx}")
        options = [c for c in numeric if c != target]
        features = st.multiselect("Input features (numeric)", options,
                                  default=options[:4], key=f"f_{algo}_{sfx}")
        if df[target].nunique() <= 20:
            with st.expander("Class balance"):
                st.bar_chart(df[target].value_counts())
    else:
        features = st.multiselect("Features to cluster on", numeric,
                                  default=numeric[:4], key=f"f_{algo}_{sfx}")
        target = None

    test_size, seed = 0.2, 42
    if category != "Clustering":
        c1, c2 = st.columns(2)
        test_size = c1.slider("Test set size", 0.1, 0.5, 0.2, 0.05, key=f"ts_{algo}",
                              help="Share of rows held back to test the model on data "
                                   "it has never seen.")
        seed = c2.number_input("Random seed", min_value=0, max_value=9999, value=42,
                               key=f"seed_{algo}",
                               help="The same seed gives the same split, so results "
                                    "are reproducible.")
    params = algorithm_controls(algo)

    if st.button("Train model", type="primary", key=f"train_{algo}"):
        if not features:
            ui.note("warn", "Select at least one feature to train.")
            return
        try:
            with st.spinner("Training…"):
                if category == "Regression":
                    result = train_linear(df, features[0], target, test_size, int(seed))
                    result["algo"] = algo
                elif category == "Classification":
                    result = train_classifier(algo, df, features, target, params,
                                              test_size, int(seed))
                else:
                    result = train_clustering(df, features, params["n_clusters"])
        except ValueError as err:
            ui.note("bad", str(err))
            return
        st.session_state[f"result_{algo}"] = result
        st.toast("Model trained. See the Results tab.", icon="✅")


def predict_panel(res, algo):
    ui.section("Try a new example",
               "Adjust the inputs and the prediction updates instantly.")
    features = res["features"]
    cols = st.columns(min(4, len(features)))
    values = {}
    for i, feat in enumerate(features):
        values[feat] = cols[i % len(cols)].number_input(
            feat, value=float(res["defaults"].get(feat, 0.0)), key=f"in_{algo}_{feat}")
    row = pd.DataFrame([values])[features]
    model = res["model"]

    if res["category"] == "Classification":
        pred = model.predict(row)[0]
        proba = model.predict_proba(row)[0]
        st.success(f"Predicted class: **{pred}**  ·  confidence {proba.max():.0%}")
        st.bar_chart(pd.Series(proba, index=[str(c) for c in res["classes"]]))
    else:
        label = model.predict(row.to_numpy(float))[0]
        st.success(f"This point would join **Cluster {label}**.")


def show_regression(res, algo):
    model, m = res["model"], res["metrics"]
    ui.metrics([
        ("Slope (w)", f"{model.weight:.3f}"),
        ("Intercept (b)", f"{model.bias:.3f}"),
        ("R²", f"{m['R²']:.3f}"),
        ("MAE", f"{m['MAE']:.2f}"),
        ("RMSE", f"{m['RMSE']:.2f}"),
    ])
    st.caption(f"Trained on {res['n_train']} rows. Scores use rows the model never saw.")

    r2 = m["R²"]
    if r2 != r2:
        ui.note("info", "R² can't be computed for this test set.")
    elif r2 < 0:
        ui.note("bad", "R² is negative, so the line predicts worse than simply using "
                       "the average. The relationship may not be linear.")
    else:
        ui.note("good" if r2 >= 0.7 else "info",
                f"The line explains about {r2:.0%} of the variation in {res['y_col']}.")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = ui.figure()
        ax.scatter(res["x"], res["y"], s=28, alpha=0.85, color=ui.ACCENT, label="Data")
        xs = np.linspace(res["x"].min(), res["x"].max(), 100)
        ax.plot(xs, model.predict(xs), color="#F2CC60", linewidth=2.2, label="Fitted line")
        ax.set_xlabel(res["x_col"])
        ax.set_ylabel(res["y_col"])
        ax.set_title("Data and fitted line")
        ax.legend()
        ui.show(fig)
    with c2:
        fig, ax = ui.figure()
        resid = res["y_test"] - res["pred"]
        ax.scatter(res["pred"], resid, s=28, alpha=0.85, color=ui.ACCENT)
        ax.axhline(0, color=ui.MUTED, linestyle="--", linewidth=1)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Error (actual − predicted)")
        ax.set_title("Residuals on test rows")
        ui.show(fig)

    ui.section("Predict a new value", "Type an X value to see what the line predicts.")
    x_new = st.number_input(res["x_col"], value=float(np.mean(res["x"])),
                            key=f"pred_{algo}")
    st.success(f"Predicted {res['y_col']}: **{model.predict([x_new])[0]:.2f}**")


def show_classification(res, algo):
    model, m, acc = res["model"], res["metrics"], res["metrics"]["Accuracy"]
    ui.metrics([
        ("Accuracy", f"{acc:.1%}"),
        ("Precision", f"{m['Precision']:.3f}"),
        ("Recall", f"{m['Recall']:.3f}"),
        ("F1-score", f"{m['F1-score']:.3f}"),
    ])
    st.caption(f"Trained on {res['n_train']} rows. Scores use rows the model never saw.")

    if res["train_acc"] - acc > 0.10:
        ui.note("warn",
                f"Training accuracy is {res['train_acc']:.0%} but test accuracy is "
                f"{acc:.0%}. The model may be memorizing the training rows (overfitting). "
                "Try a simpler setting.")
    elif acc < res["baseline"] + 0.03:
        ui.note("warn",
                f"Accuracy is close to always guessing the most common class "
                f"({res['baseline']:.0%}). Look at recall and F1 instead.")
    else:
        ui.note("good",
                f"Training ({res['train_acc']:.0%}) and test ({acc:.0%}) accuracy are "
                "close, so the model generalizes reasonably well.")
    if algo == "K-Nearest Neighbours (KNN)":
        ui.note("info", f"Each prediction is decided by the {res['params']['k']} "
                        "closest training rows.")

    left, right = st.columns(2)
    with left:
        cm = res["cm"]
        labels = [str(c) for c in res["classes"]]
        fig, ax = ui.figure(figsize=(5, 4.2))
        ax.imshow(cm, cmap="viridis")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion matrix")
        ax.grid(False)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="black" if cm[i, j] > cm.max() / 2 else "white")
        ui.show(fig)
    with right:
        st.markdown("**Test-set predictions**")
        table = pd.DataFrame({"Actual": np.asarray(res["y_test"]),
                              "Predicted": res["pred"]})
        table["Correct"] = table["Actual"] == table["Predicted"]
        st.dataframe(table, height=340)
        full = res["X_test"].reset_index(drop=True).assign(
            Actual=table["Actual"], Predicted=table["Predicted"])
        st.download_button("Download predictions (CSV)", full.to_csv(index=False),
                           "predictions.csv", "text/csv", key=f"dl_{algo}")

    if algo == "Decision Tree Classifier":
        ui.section("What the tree learned")
        st.markdown("**Feature importance**")
        imp = pd.Series(model.feature_importances(res["features"])).sort_values(ascending=False)
        st.bar_chart(imp)
        st.markdown("**The decision tree**")
        fig, ax = plt.subplots(figsize=(12, 5.5))
        with plt.rc_context({"text.color": ui.BG}):
            plot_tree(model.tree_classifier, feature_names=res["features"],
                      class_names=labels, filled=True, rounded=True,
                      fontsize=8, ax=ax)
        ui.show(fig)
    elif algo == "Logistic Regression":
        ui.section("Feature influence",
                   "Coefficients are on standardized features. Positive values push "
                   "toward a class, negative values push away.")
        coefs = model.coefficients(res["features"])
        first = next(iter(coefs.values()))
        if isinstance(first, dict):
            st.dataframe(pd.DataFrame(coefs).round(3))
        else:
            st.bar_chart(pd.Series(coefs).sort_values())

    predict_panel(res, algo)


def show_clustering(res, algo):
    sil, k = res["silhouette"], res["k"]
    ui.metrics([
        ("Clusters (K)", str(k)),
        ("Silhouette score", "n/a" if sil != sil else f"{sil:.3f}"),
        ("Inertia", f"{res['inertia']:.1f}"),
        ("Largest cluster", f"{res['sizes'].max() / res['sizes'].sum():.0%}"),
    ])
    if sil != sil:
        ui.note("info", "The silhouette score needs at least two clusters with data in each.")
    elif sil < 0.25:
        ui.note("warn", "The silhouette score is low, so the clusters overlap. "
                        "Try a different K or different features.")
    elif sil < 0.5:
        ui.note("info", "The clusters are moderately well separated.")
    else:
        ui.note("good", "The clusters are well separated.")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = ui.figure()
        ax.scatter(res["pts"][:, 0], res["pts"][:, 1], c=res["labels"],
                   cmap="viridis", s=26, alpha=0.9)
        ax.scatter(res["cents"][:, 0], res["cents"][:, 1], marker="X", s=220,
                   c="#FF6B6B", edgecolors="white", linewidths=1, label="Centres")
        ax.set_title("Clusters (2D view)")
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.legend()
        ui.show(fig)
    with c2:
        fig, ax = ui.figure()
        ax.plot(res["ks"], res["inertias"], marker="o", color=ui.ACCENT)
        ax.axvline(k, color="#FF6B6B", linestyle="--", label=f"K = {k}")
        ax.set_xlabel("K")
        ax.set_ylabel("Inertia")
        ax.set_title("Elbow method")
        ax.legend()
        ui.show(fig)

    c3, c4 = st.columns([1, 2])
    with c3:
        st.markdown("**Cluster sizes**")
        st.bar_chart(pd.Series(res["sizes"],
                               index=[f"Cluster {i}" for i in range(k)]))
    with c4:
        st.markdown("**Average of each feature per cluster**")
        st.dataframe(res["profile"].round(2))

    labelled = res["X_raw"].assign(Cluster=res["labels"])
    st.download_button("Download data with cluster labels (CSV)",
                       labelled.to_csv(index=False), "kmeans_clusters.csv",
                       "text/csv", key=f"dl_{algo}")
    predict_panel(res, algo)


def show_results(category, algo):
    res = st.session_state.get(f"result_{algo}")
    if res is None:
        ui.empty_state("📈", "No results yet",
                       "Train a model in step 2 and your results will appear here.")
        return
    if category == "Regression":
        show_regression(res, algo)
    elif category == "Classification":
        show_classification(res, algo)
    else:
        show_clustering(res, algo)


# ---------------------------------------------------------------- tabs

with tab_data:
    df = data_panel(category)

with tab_config:
    if df is None:
        ui.empty_state("⚙️", "Load data first",
                       "Complete step 1 to choose features and train a model.")
    else:
        configure_and_train(category, algo, df)

with tab_results:
    show_results(category, algo)
