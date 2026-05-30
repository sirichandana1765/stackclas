import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.title("Stacking Classification")

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

st.dataframe(df.head())

if st.button("Train Model"):
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    base_models = [
        ("rf", RandomForestClassifier()),
        ("dt", DecisionTreeClassifier())
    ]

    model = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(max_iter=1000)
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    st.write("Accuracy:", accuracy_score(y_test, preds))

    fig = px.histogram(x=preds, title="Predictions")
    st.plotly_chart(fig)