# Airline Fare Prediction - ML Pipeline

Predict airline ticket prices using machine learning with an interactive web interface for real-time predictions.

**Smart fare prediction made simple** - Train multiple ML models, compare performance, and get instant price estimates through an intuitive Streamlit interface. Built for demonstrating end-to-end data science capabilities.

## Highlights

- **Multiple ML Models**: Linear Regression vs Random Forest comparison
- **Interactive Web App**: Real-time fare prediction with Streamlit
- **Batch Processing**: Upload CSV files for bulk predictions
- **Model Performance Dashboard**: Visual comparison of model metrics
- **Feature Engineering**: Duration conversion and categorical encoding
- **Export Results**: Download predictions as CSV

## Quickstart

1) Clone and install

```bash
git clone https://github.com/gentkadriu/airline-fare-prediction.git
cd airline-fare-prediction
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2) Run the app

```bash
streamlit run app.py
```

## How to use

1) **Quick Prediction**: Use the sidebar to input flight details and get instant fare estimates
2) **Model Analysis**: View performance metrics and model comparison charts
3) **Batch Processing**: Upload a CSV file with flight data for bulk predictions
4) **Download Results**: Export predictions as CSV for further analysis

## Model Performance

| Model | RMSE | MAE | R² Score |
|-------|------|-----|----------|
| Linear Regression | 6,196.86 | 4,253.68 | 0.926 |
| Random Forest | 10,628.49 | 8,476.36 | 0.781 |

## Tech notes

- **Dataset**: 300,153 flight records with 11 features
- **Preprocessing**: One-hot encoding for categoricals, StandardScaler for numericals
- **Models**: Linear Regression, Random Forest Regressor
- **Artifacts**: Saved pipeline and metrics in `artifacts/` folder

## Project Structure

```
airline-fare-prediction/
├── app.py                         # Streamlit web application
├── Airline_Fare_Prediction.ipynb  # Analysis notebook
├── sample_data.csv               # Sample dataset (1000 records)
├── artifacts/                    # Model artifacts
│   ├── pipeline.pkl             # Trained model
│   └── metrics.json             # Performance metrics
└── requirements.txt              # Dependencies
```

## Analysis Notebook

Run `jupyter notebook Airline_Fare_Prediction.ipynb` to explore:
- Data preprocessing and feature engineering
- Exploratory data analysis with visualizations
- Model training and evaluation
- Performance comparison between algorithms
