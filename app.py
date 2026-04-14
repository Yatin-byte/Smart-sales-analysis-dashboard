import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.cluster import KMeans

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC

st.set_page_config(page_title="Smart Sales Dashboard", layout="wide")

# ---------- UI ----------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #1e1e2f, #2b2b3c);
    color: white;
}
h1 {
    color: #e5e7eb;
}
div[data-baseweb="select"] {
    background-color: #020617 !important;
    border: 2px solid #ef4444 !important;
    border-radius: 12px !important;
}
.stTabs [data-baseweb="tab"] {
    background: #111827;
    border-radius: 10px;
    padding: 10px;
    color: white;
}
.stTabs [aria-selected="true"] {
    background: #ef4444;
}
.card {
    background: #020617;
    padding: 20px;
    border-radius: 15px;
}
.error-box {
    background: #3f1d1d;
    color: #fca5a5;
    padding: 10px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------- TITLE ----------
st.markdown("<h1>📊 Smart Sales ML Pipeline Dashboard</h1>", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
st.sidebar.header("📂 Upload Data")
file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if file:
    df = pd.read_csv(file)
    st.sidebar.success("Uploaded!")

    numeric_df = df.select_dtypes(include=np.number)

    # ---------- PROBLEM TYPE ----------
    st.markdown("## 1. Problem Definition")
    problem_type = st.selectbox("Problem Type", ["Regression", "Classification"])

    # Target
    target = st.sidebar.selectbox("🎯 Target", numeric_df.columns)

    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "EDA", "Cleaning", "Feature Selection",
        "Training", "Performance", "Clustering"
    ])

    # ---------- TAB 1: EDA ----------
    with tab1:
        st.header("📊 Exploratory Data Analysis")

        col1, col2, col3 = st.columns(3)
        col1.metric("💰 Sales", int(df["Sales"].sum()) if "Sales" in df else "N/A")
        col2.metric("📈 Profit", int(df["Profit"].sum()) if "Profit" in df else "N/A")
        col3.metric("📦 Orders", len(df))

        st.dataframe(df.head())

        col = st.selectbox("Select Column", numeric_df.columns)
        fig, ax = plt.subplots()
        sns.histplot(df[col], kde=True, ax=ax)
        st.pyplot(fig)

        # 🔥 Correlation Heatmap
        st.markdown("### 🔥 Correlation Heatmap")
        fig, ax = plt.subplots()
        sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

    # ---------- TAB 2: Cleaning ----------
    with tab2:
        st.header("🧹 Cleaning & Outliers")

        method = st.selectbox("Imputation", ["Mean", "Median", "Mode"])
        outlier = st.selectbox("Outlier Method", ["Isolation Forest", "IQR", "DBSCAN"])

        if st.button("Apply Cleaning"):
            try:
                if method == "Mean":
                    df.fillna(df.mean(numeric_only=True), inplace=True)
                elif method == "Median":
                    df.fillna(df.median(numeric_only=True), inplace=True)
                else:
                    df.fillna(df.mode().iloc[0], inplace=True)

                st.success("Cleaned!")

            except Exception as e:
                st.markdown(f'<div class="error-box">{str(e)}</div>', unsafe_allow_html=True)

    # ---------- TAB 3: Feature Selection ----------
    with tab3:
        st.header("🔍 Feature Selection")

        X = numeric_df.drop(columns=[target])
        y = numeric_df[target]

        k = st.slider("Features", 1, len(X.columns), 2)

        selector = SelectKBest(f_regression, k=k)
        selector.fit(X, y)

        selected = X.columns[selector.get_support()]
        st.write("Selected Features:", selected)

    # ---------- TAB 4: Training ----------
    with tab4:
        st.header("🤖 Model Training")

        X = numeric_df.drop(columns=[target])
        y = numeric_df[target]

        if problem_type == "Regression":
            model_name = st.selectbox("Model", ["Linear", "Random Forest", "SVR"])
        else:
            model_name = st.selectbox("Model", ["Logistic", "Random Forest", "SVM"])

        if st.button("Train"):

            if problem_type == "Classification":
                y = (y > y.median()).astype(int)

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

            if problem_type == "Regression":
                model = LinearRegression() if model_name == "Linear" else RandomForestRegressor() if model_name == "Random Forest" else SVR()
            else:
                model = LogisticRegression(max_iter=1000) if model_name == "Logistic" else RandomForestClassifier() if model_name == "Random Forest" else SVC()

            model.fit(X_train, y_train)

            st.session_state.model = model
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test

            st.success("Model Trained!")

    # ---------- TAB 5: Performance ----------
    with tab5:
        st.header("📈 Model Performance")

        if "model" in st.session_state:

            model = st.session_state.model
            X_test = st.session_state.X_test
            y_test = st.session_state.y_test

            preds = model.predict(X_test)

            if problem_type == "Regression":
                mse = mean_squared_error(y_test, preds)
                rmse = np.sqrt(mse)

                st.metric("MSE", round(mse, 2))
                st.metric("RMSE", round(rmse, 2))

            else:
                acc = accuracy_score(y_test, preds)
                st.metric("Accuracy", round(acc, 2))

                cm = confusion_matrix(y_test, preds)
                fig, ax = plt.subplots()
                sns.heatmap(cm, annot=True, cmap="Blues", ax=ax)
                st.pyplot(fig)

            # 🔮 Prediction
            st.markdown("## 🔮 Predict New Data")

            input_data = []
            for col in X_test.columns:
                val = st.number_input(f"Enter {col}", value=0.0)
                input_data.append(val)

            if st.button("Predict"):
                arr = np.array(input_data).reshape(1, -1)
                pred = model.predict(arr)[0]

                if problem_type == "Regression":
                    st.success(f"📈 Predicted Value: {round(pred,2)}")
                else:
                    label = "High" if pred == 1 else "Low"
                    st.success(f"📊 Category: {label}")

        else:
            st.warning("Train model first!")

    # ---------- TAB 6: Clustering ----------
    with tab6:
        st.header("🧠 Clustering")

        features = st.multiselect("Features", numeric_df.columns)

        if len(features) >= 2:
            X = numeric_df[features]
            k = st.slider("Clusters", 2, 6, 3)

            model = KMeans(n_clusters=k)
            df["Cluster"] = model.fit_predict(X)

            st.dataframe(df.head())

            fig, ax = plt.subplots()
            sns.scatterplot(x=X.iloc[:,0], y=X.iloc[:,1], hue=df["Cluster"], ax=ax)
            st.pyplot(fig)
