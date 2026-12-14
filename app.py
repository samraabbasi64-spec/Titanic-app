import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")
st.title("🚢 Titanic Survival Predictor")
st.write("Enter the passenger's details and the model will predict whether they would have survived.")

NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CAT = ["Sex", "Embarked"]
COLUMNS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]


@st.cache_resource
def train_model():
    df = pd.read_csv("titanic.csv")
    X = df[COLUMNS]
    y = df["Survived"]
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUM),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CAT),
    ])
    model = Pipeline([
        ("prep", prep),
        ("model", RandomForestClassifier(random_state=42)),
    ])
    model.fit(X, y)
    return model


model = train_model()

PORTS = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class (1 = highest)", [1, 2, 3], index=2)
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.slider("Age", 1, 80, 30)
    embarked = st.selectbox("Port of Embarkation", list(PORTS), format_func=lambda x: PORTS[x])

with col2:
    sibsp = st.slider("Siblings / Spouses aboard", 0, 8, 0)
    parch = st.slider("Parents / Children aboard", 0, 6, 0)
    fare = st.slider("Ticket Fare (£)", 0.0, 520.0, 32.0, 1.0)

if st.button("Predict"):
    data = pd.DataFrame(
        [[pclass, sex, age, sibsp, parch, fare, embarked]],
        columns=COLUMNS,
    )
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0]

    if prediction == 1:
        st.success(f"✅ Likely **Survived** | Confidence: {probability[1] * 100:.1f}%")
    else:
        st.error(f"❌ Likely **Did not survive** | Confidence: {probability[0] * 100:.1f}%")

    st.bar_chart(pd.DataFrame({"Probability": probability},
                              index=["Did not survive", "Survived"]))

st.caption("This is a practice project based on historical data.")
