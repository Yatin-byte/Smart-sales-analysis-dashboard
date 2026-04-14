import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.cluster import KMeans

st.set_page_config(page_title="Smart Sales Dashboard", layout="wide")

# ----------- UI STYLE -----------
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
h1 {
    color: #1f4e79;
    text-align: center;
}
.stTabs [data-baseweb="tab-list"] {
    justify-content: center;
}
.stTabs [data-baseweb="tab"] {
    font-size: 16px;
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)

# ----------- TITLE -----------
st.markdown("<h1>📊 Smart Sales ML Pipeline Dashboard</h1>", unsafe_allow_html=True)
st.markdown("### 🚀 Interactive Data Analysis | ML | Insights")

# ----------- SIDEBAR -----------
st.sidebar.markdown("## 📂 Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])

st.sidebar.markdown("---")

# ----------- MAIN -----------
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("File Uploaded!")

    numeric_df = df.select_dtypes(include=np.number)

    # Target selection (global)
    target = st.sidebar.selectbox("🎯 Select Target Variable", numeric_df.columns)

    # Optional filter
    if "Region" in df.columns:
        region = st.sidebar.multiselect("🌍 Select Region", df["Region"].unique())
        if region:
            df = df[df["Region"].isin(region)]

    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Data & EDA",
        "Cleaning",
        "Feature Selection",
        "Model Training",
        "Performance",
        "Clustering"
    ])

    # ----------- TAB 1: EDA -----------
    with tab1:
        st.header("📊 Exploratory Data Analysis")

        # KPI Cards
        col1, col2, col3 = st.columns(3)

        col1.metric("💰 Total Sales", int(df["Sales"].sum()) if "Sales" in df.columns else "N/A")
        col2.metric("📈 Total Profit", int(df["Profit"].sum()) if "Profit" in df.columns else "N/A")
        col3.metric("📦 Total Orders", len(df))

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📄 Dataset Preview")
            st.dataframe(df.head())

        with col2:
            st.markdown("### 📊 Summary Statistics")
            st.write(df.describe())

        # Graphs
        st.markdown("## 📈 Visualizations")

        num_cols = df.select_dtypes(include=np.number).columns

        col1, col2 = st.columns(2)

        with col1:
            col = st.selectbox("Select column", num_cols)
            fig, ax = plt.subplots()
            sns.histplot(df[col], kde=True, ax=ax)
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots()
            sns.boxplot(y=df[col], ax=ax)
            st.pyplot(fig)

        st.markdown("### 🔥 Correlation Heatmap")
        fig, ax = plt.subplots()
        sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

        st.markdown("### 📉 Scatter Plot")
        x_axis = st.selectbox("X-axis", num_cols)
        y_axis = st.selectbox("Y-axis", num_cols)
        fig, ax = plt.subplots()
        sns.scatterplot(x=df[x_axis], y=df[y_axis], ax=ax)
        st.pyplot(fig)

    # ----------- TAB 2: Cleaning -----------
    with tab2:
        st.header("🧹 Data Cleaning")

        if st.checkbox("Show Missing Values"):
            st.write(df.isnull().sum())

        if st.button("Fill Missing Values"):
            df.fillna(df.mean(numeric_only=True), inplace=True)
            st.success("✅ Missing values filled!")

    # ----------- TAB 3: Feature Selection -----------
    with tab3:
        st.header("🔍 Feature Selection")

        X = numeric_df.drop(columns=[target])
        y = numeric_df[target]

        k = st.slider("Select number of features", 1, len(X.columns), 2)

        selector = SelectKBest(score_func=f_regression, k=k)
        selector.fit(X, y)

        selected_features = X.columns[selector.get_support()]

        st.write("✅ Selected Features:", selected_features)
        st.dataframe(df[selected_features])

    # ----------- TAB 4: Model Training -----------
    from sklearn.linear_model import LinearRegression, LogisticRegression

    with tab4:
        st.header("🤖 Model Training")

        X = numeric_df.drop(columns=[target])
        y_reg = numeric_df[target]

        # Classification target
        threshold = y_reg.median()
        y_clf = (y_reg > threshold).astype(int)

        if st.button("🚀 Train Models"):

            X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2)

            # Regression Model
            reg_model = LinearRegression()
            reg_model.fit(X_train, y_train_reg)

            # Classification Model
            _, _, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2)

            clf_model = LogisticRegression()
            clf_model.fit(X_train, y_train_clf)

            st.success("✅ Both Models Trained!")

            # Save everything
            st.session_state.reg_model = reg_model
            st.session_state.clf_model = clf_model
            st.session_state.X_test = X_test
            st.session_state.y_test_reg = y_test_reg
            st.session_state.y_test_clf = y_test_clf

    # ----------- TAB 5: Performance + Prediction -----------
    from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix

    with tab5:
        st.header("📈 Model Performance")

        if "reg_model" in st.session_state:

            reg_model = st.session_state.reg_model
            clf_model = st.session_state.clf_model
            X_test = st.session_state.X_test
            y_test_reg = st.session_state.y_test_reg
            y_test_clf = st.session_state.y_test_clf

            # -------- REGRESSION --------
            st.subheader("📊 Regression Performance")

            y_pred_reg = reg_model.predict(X_test)
            mse = mean_squared_error(y_test_reg, y_pred_reg)
            rmse = np.sqrt(mse)

            col1, col2 = st.columns(2)
            col1.metric("MSE", round(mse, 2))
            col2.metric("RMSE", round(rmse, 2))

            # -------- CLASSIFICATION --------
            st.subheader("📊 Classification Performance")

            y_pred_clf = clf_model.predict(X_test)
            acc = accuracy_score(y_test_clf, y_pred_clf)

            st.metric("🎯 Accuracy", round(acc, 2))

            cm = confusion_matrix(y_test_clf, y_pred_clf)

            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

            st.pyplot(fig)

            # -------- PREDICTION --------
            st.markdown("## 🔮 Predict New Data")

            input_data = []

            for col in X_test.columns:
                val = st.number_input(f"Enter {col}", value=0.0)
                input_data.append(val)

            if st.button("Predict"):
                input_array = np.array(input_data).reshape(1, -1)

                reg_pred = reg_model.predict(input_array)[0]
                clf_pred = clf_model.predict(input_array)[0]

                label = "High" if clf_pred == 1 else "Low"

                st.success(f"📈 Predicted Value: {round(reg_pred,2)}")
                st.success(f"📊 Category: {label}")

        else:
            st.warning("⚠️ Train model first!")

    # ----------- TAB 6: Clustering -----------
    with tab6:
        st.header("🧠 Customer Segmentation (K-Means)")

        features = st.multiselect("Select features for clustering", numeric_df.columns)

        if len(features) >= 2:
            X = numeric_df[features]

            k = st.slider("Select number of clusters", 2, 6, 3)

            kmeans = KMeans(n_clusters=k)
            df['Cluster'] = kmeans.fit_predict(X)

            st.dataframe(df[['Cluster'] + list(features)].head())

            fig, ax = plt.subplots()
            sns.scatterplot(x=X.iloc[:,0], y=X.iloc[:,1], hue=df['Cluster'], palette='viridis', ax=ax)
            st.pyplot(fig)