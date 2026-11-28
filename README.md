# E-Commerce Customer Segmentation

An interactive Streamlit dashboard and machine-learning notebook for exploring e-commerce customer segmentation, purchase behavior, churn risk, and RFM-style metrics.

## Project Structure

```text
app/
  api.py                       # FastAPI churn-risk prediction API
  dashboard.py                 # Interactive Streamlit dashboard
  helper.py                    # Data loading and chart helpers
  model_features.py            # Shared tuned-model feature engineering
  customer_segmentation_app.py # Tuned CatBoost churn prediction app
  customer_segmentation_gradio.py # Gradio alternative churn prediction app
data/
  row/
    E-commerce_Customer_Segmentation_2026.csv
Models/
  tuned_catboost_model.pkl     # Tuned CatBoost churn model
notebook/
  E_commerce.ipynb             # Data analysis and model training notebook
requirements.txt
```

## Dataset

The dashboard loads:

```text
data/row/E-commerce_Customer_Segmentation_2026.csv
```

The dataset must include customer IDs, segments, purchase totals, spending, satisfaction, recency, preferred categories, location, and churn-risk fields.

## Setup

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation scripts, use:

```powershell
.\\.venv\\Scripts\\activate.bat
```

## Run the Dashboard

From the project root:

```powershell
streamlit run app/dashboard.py
```

Streamlit will print a local URL, normally `http://localhost:8501`.

## Run the Churn Prediction App

From the project root:

```powershell
streamlit run app/customer_segmentation_app.py
```

The app loads `Models/tuned_catboost_model.pkl` and derives the model's engineered features from the entered customer data.

## Run the Gradio Alternative

From the project root:

```powershell
python -m app.customer_segmentation_gradio
```

Open the local URL printed by Gradio. The interface uses the same tuned model and shared feature engineering as the Streamlit app.

## Run the Prediction API

Start the API from the project root:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app.api:app --reload
```

The model must be present at `Models/tuned_catboost_model.pkl`. Open `http://localhost:8000/docs` for interactive API documentation, or `http://localhost:8000/schema` to see the required prediction fields. `POST /predict` accepts one customer in a `customer` object; `POST /predict/batch` accepts up to 100 customers in a `customers` array. The API computes the engineered features used to train the tuned CatBoost model.

## Run the API with Docker

Build the image from the project root:

```powershell
docker build -f Docker/Dockerfile -t ecommerce-customer-segmentation-api .
```

Start the API:

```powershell
docker run --rm -p 8000:8000 ecommerce-customer-segmentation-api
```

Open `http://localhost:8000/docs` in your browser.

## Run the Notebook

```powershell
python -m pip install jupyter
jupyter notebook notebook/E_commerce.ipynb
```

## Dashboard Features

- Filter customers by segment and recency
- View customer, purchase, spend, and satisfaction summaries
- Explore preferred categories and churn-risk distribution
- Identify top customer locations
- Compare top customers by purchase frequency and monetary value
- Review recency for the most recent purchases

## Notes

The dashboard's recency value is expressed as days since the last purchase. The included data source does not contain transaction timestamps or seller locations.
