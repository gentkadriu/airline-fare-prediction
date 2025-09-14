import json
import pathlib
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_PATH = pathlib.Path("artifacts/pipeline.pkl")
METRIC_PATH = pathlib.Path("artifacts/metrics.json")
FEATURE_LIST = [
    "airline", "flight", "source_city", "departure_time", "stops",
    "arrival_time", "destination_city", "class", "duration", "days_left"
]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metrics():
    with open(METRIC_PATH) as f:
        return json.load(f)

@st.cache_data
def load_sample_data():
    return pd.read_csv('sample_data.csv')

model = load_model()
metrics = load_metrics()

enc = model.named_steps["pre"].named_transformers_["cat"]
cat_cols = [
    "airline", "flight", "source_city", "departure_time", "stops",
    "arrival_time", "destination_city", "class"
]
cats = dict(zip(cat_cols, enc.categories_))

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to …", ["🔮 Quick quote", "📈 Model report", "📊 Data insights"])

if page == "🔮 Quick quote":
    st.title("✈️  Airline Fare – instant estimator")

    airline = st.selectbox("Airline", sorted(cats["airline"]))
    flight = st.text_input("Flight number")
    source_city = st.selectbox("Source city", sorted(cats["source_city"]))
    departure_time = st.selectbox("Departure period", cats["departure_time"])
    num_stops = st.selectbox("Stops", cats["stops"])
    arrival_time = st.selectbox("Arrival period", cats["arrival_time"])
    destination_city = st.selectbox("Destination city", sorted(cats["destination_city"]))
    flight_class = st.radio("Class", cats["class"])
    duration = st.number_input("Duration (min)", min_value=0)
    days_left = st.number_input("Days until flight", min_value=0)

    if st.button("Predict fare"):
        row = pd.DataFrame(
            [[airline, flight, source_city, departure_time, num_stops,
              arrival_time, destination_city, flight_class, duration, days_left]],
            columns=FEATURE_LIST
        )
        fare = model.predict(row)[0]
        st.success(f"Estimated fare: **${fare:,.2f}**")

elif page == "📈 Model report":
    st.title("📈  Model performance & batch scoring")

    st.subheader("Hold-out test-set performance")
    col1, col2 = st.columns(2)
    col1.metric("RMSE", f"{metrics['rmse']:.2f}")
    col2.metric("R²", f"{metrics['r2']:.3f}")

    fig, ax = plt.subplots()
    sns.barplot(x=list(metrics["models"].keys()), y=list(metrics["models"].values()), ax=ax)
    ax.set_ylabel("RMSE ↓")
    st.pyplot(fig)

    st.subheader("Score your own CSV")
    file = st.file_uploader("Upload a CSV with the same columns as the training data")
    if file:
        df = pd.read_csv(file)
        preds = model.predict(df[FEATURE_LIST])
        st.dataframe(df.assign(prediction=preds))
        csv = df.assign(prediction=preds).to_csv(index=False).encode()
        st.download_button("📥 Download predictions", csv, "predictions.csv")

else:
    st.title("📊  Data insights & analysis")
    
    df = load_sample_data()
    
    st.subheader("Dataset Overview")
    st.write(f"**Sample Records**: {len(df):,} flights (showing sample data)")
    st.write(f"**Features**: 11 (airline, cities, timing, duration, class, etc.)")
    st.write(f"**Price Range**: ${df['price'].min():,} - ${df['price'].max():,}")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Average Price", f"${df['price'].mean():,.2f}")
    with col2:
        st.metric("Median Price", f"${df['price'].median():,.2f}")
    
    st.subheader("Top Airlines by Average Price")
    airline_prices = df.groupby('airline')['price'].mean().sort_values(ascending=False)
    st.bar_chart(airline_prices)
    
    st.subheader("Price Distribution by Class")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x='class', y='price', ax=ax)
    ax.set_title("Price Distribution by Flight Class")
    ax.set_ylabel("Price ($)")
    st.pyplot(fig)
