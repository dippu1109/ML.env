"""Plain-English catalogue of tasks and algorithms shown in the app."""

CATEGORIES = {
    "Regression": "Predict a number",
    "Classification": "Predict a category",
    "Clustering": "Discover hidden groups",
}

ALGORITHMS = {
    "Linear Regression": dict(
        category="Regression",
        icon="📊",
        difficulty="Beginner",
        summary="Fits a straight line through your data and uses it to predict a number.",
        how="It finds the slope and intercept that keep the points as close to the line as possible (least squares).",
        formula=r"y = w\,x + b",
        best_for="Relationships that are roughly straight, such as study hours and marks.",
        watch_out="Outliers and curved patterns can pull the line off course.",
    ),
    "Logistic Regression": dict(
        category="Classification",
        icon="📈",
        difficulty="Beginner",
        summary="Estimates the probability of each class, then picks the most likely one.",
        how="It takes a weighted sum of the features and squashes it into a probability between 0 and 1.",
        formula=r"P(y=1 \mid x) = \frac{1}{1+e^{-(b_0 + b_1 x_1 + \dots)}}",
        best_for="Yes/no or multi-class decisions, such as pass/fail or churn/stay.",
        watch_out="Coefficients are shown on standardized features, so compare their sizes, not their raw values.",
    ),
    "Decision Tree Classifier": dict(
        category="Classification",
        icon="🌳",
        difficulty="Beginner",
        summary="Predicts by asking a series of yes/no questions about the features.",
        how="At each step it picks the question that separates the classes best, then repeats inside each branch.",
        formula=None,
        best_for="Explaining decisions. The tree can be read like a flowchart.",
        watch_out="Deep trees memorize the training data and overfit. Limit the max depth.",
    ),
    "K-Nearest Neighbours (KNN)": dict(
        category="Classification",
        icon="📍",
        difficulty="Beginner",
        summary="Classifies a point by looking at its closest neighbours and taking a vote.",
        how="For a new point it finds the k nearest training points and predicts the most common class among them.",
        formula=r"\hat{y} = \operatorname{mode}\{\, y_i : x_i \in N_k(x) \,\}",
        best_for="Small to medium datasets where similar items tend to share a label.",
        watch_out="Features need comparable scales (the app scales them for you). Can be slow on very large data.",
    ),
    "K-Means Clustering": dict(
        category="Clustering",
        icon="🔵",
        difficulty="Intermediate",
        summary="Groups rows into K clusters without needing a target column.",
        how="It places K centres, assigns each point to its nearest centre, moves each centre to the mean of its points, and repeats until nothing changes.",
        formula=r"\min \sum_{j=1}^{K} \sum_{x \in C_j} \lVert x - \mu_j \rVert^2",
        best_for="Finding customer segments or natural groupings when you have no labels.",
        watch_out="You must choose K. The elbow chart and silhouette score are guides, not final answers.",
    ),
}
