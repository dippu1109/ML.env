
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from linear_regression import LinearRegression
from logistic_regression import LogisticRegressionModel
from kmeans_clustering import KMeansClustering

st.set_page_config(page_title="ML.env", layout="centered")

st.title("ML.env")
st.caption("Explore. Experiment. Evolve.")

# Select algorithm
algorithm = st.selectbox(
    "Choose Machine Learning Algorithm",
    [
        "Linear Regression",
        "Logistic Regression",
        "K-Means Clustering"
    ]
)

# ---------------- LINEAR REGRESSION ----------------

if algorithm == "Linear Regression":

    st.subheader("📊 Linear Regression")

    model = LinearRegression()

    input_mode = st.radio(
        "Choose input method:",
        ["📁 Upload CSV", "📝 Manual Entry"],
        horizontal=True
    )

    x = y = None

    if input_mode == "📁 Upload CSV":

        uploaded_file = st.file_uploader(
            "Upload CSV file", type=["csv"]
        )

        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.write(df.head())

            x_col = st.selectbox("Select X column", df.columns)
            y_col = st.selectbox("Select Y column", df.columns)

            x = df[x_col].values
            y = df[y_col].values

    else:

        num_points = st.number_input(
            "Number of data points",
            min_value=2, max_value=20, value=5
        )

        x = []
        y = []

        for i in range(num_points):
            col1, col2 = st.columns(2)

            with col1:
                x.append(st.number_input(f"X {i+1}", key=f"x_{i}"))

            with col2:
                y.append(st.number_input(f"Y {i+1}", key=f"y_{i}"))

    if x is not None and y is not None:

        if st.button("Train Model"):

            model.fit(x, y)
            y_pred = model.predict(x)

            st.success("Model trained successfully!")

            st.write("Weight:", model.weight)
            st.write("Bias:", model.bias)

            fig, ax = plt.subplots()
            ax.scatter(x, y, label="Actual Data")
            ax.plot(x, y_pred, color="red", label="Prediction")
            ax.legend()

            st.pyplot(fig)


# ---------------- LOGISTIC REGRESSION ----------------

elif algorithm == "Logistic Regression":

    st.subheader("📈 Logistic Regression")

    model = LogisticRegressionModel()

    uploaded_file = st.file_uploader(
        "Upload CSV file", type=["csv"]
    )

    if uploaded_file:

        df = pd.read_csv(uploaded_file)

        st.write("Dataset Preview:")
        st.dataframe(df.head())

        target = st.selectbox(
            "Select Target Column",
            df.columns
        )

        features = st.multiselect(
            "Select Input Features",
            [col for col in df.columns if col != target]
        )

        if st.button("Train Model"):

            if not features:
                st.warning("Please select at least one feature.")

            else:

                X = df[features]
                y = df[target]

                from sklearn.model_selection import train_test_split
                from sklearn.metrics import accuracy_score

                class_counts = y.value_counts()

                if class_counts.min() < 2:
                    st.error("Each class must have at least 2 rows.")
                    st.stop()

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y,
                    test_size=0.2,
                    random_state=42,
                    stratify=y
                )

                model.fit(X_train, y_train)

                predictions = model.predict(X_test)

                accuracy = accuracy_score(y_test, predictions)

                st.success("Model trained successfully!")

                st.metric(
                    "Model Accuracy",
                    f"{accuracy * 100:.2f}%"
                )

                results = pd.DataFrame({
                    "Actual": y_test.values,
                    "Predicted": predictions
                })

                st.write("Prediction Results:")
                st.dataframe(results)


# ---------------- K-MEANS CLUSTERING ----------------

elif algorithm == "K-Means Clustering":

    st.subheader("🔵 K-Means Clustering")

    uploaded_file = st.file_uploader(
        "Upload CSV file", type=["csv"]
    )

    if uploaded_file:

        df = pd.read_csv(uploaded_file)

        st.write("Dataset Preview:")
        st.dataframe(df.head())

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        features = st.multiselect(
            "Select Input Features",
            numeric_columns
        )

        n_clusters = st.slider(
            "Number of Clusters",
            min_value=2,
            max_value=10,
            value=3
        )

        if st.button("Train Model"):

            if not features:
                st.warning("Please select at least one feature.")

            else:

                X = df[features].dropna()

                if len(X) < n_clusters:
                    st.error(
                        "Number of rows must be greater than or equal "
                        "to the number of clusters."
                    )

                else:

                    model = KMeansClustering(
                        n_clusters=n_clusters
                    )

                    model.fit(X)

                    predictions = model.predict(X)

                    st.success("Clustering completed successfully!")

                    # Show cluster results
                    results = X.copy()
                    results["Cluster"] = predictions

                    st.write("Cluster Results:")
                    st.dataframe(results)

                    # Show number of rows in each cluster
                    st.write("Cluster Distribution:")

                    cluster_counts = pd.Series(
                        predictions
                    ).value_counts().sort_index()

                    st.bar_chart(cluster_counts)

                    # Visualize clusters
                    st.write("Cluster Visualization:")

                    fig, ax = plt.subplots()

                    if len(features) >= 2:

                        scatter = ax.scatter(
                            X.iloc[:, 0],
                            X.iloc[:, 1],
                            c=predictions,
                            cmap="viridis"
                        )

                        ax.set_xlabel(features[0])
                        ax.set_ylabel(features[1])

                    else:

                        ax.scatter(
                            X.iloc[:, 0],
                            predictions,
                            c=predictions,
                            cmap="viridis"
                        )

                        ax.set_xlabel(features[0])
                        ax.set_ylabel("Cluster")

                    ax.set_title("K-Means Clustering")
                    fig.colorbar(scatter if len(features) >= 2 else None, ax=ax) if len(features) >= 2 else None

                    st.pyplot(fig)
