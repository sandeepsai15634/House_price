from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from sqlalchemy import create_engine

app = FastAPI(title="House Price Prediction API (Random Forest)")

model = joblib.load("house_price_rf_model.pkl")

engine = create_engine(
    "postgresql+psycopg2://postgres:sandeep%4010@localhost:5432/realestate_ml"
)

class HouseInput(BaseModel):
    area_sqft: int
    bedrooms: int
    bathrooms: int
    age: int
    location_score: float

@app.post("/predict")
def predict_price(data: HouseInput):
    df = pd.DataFrame([data.dict()])
    price = model.predict(df)
    return {"predicted_price": float(price[0])}

@app.post("/predict/latest")
def predict_latest_from_db():
    query = """
    SELECT area_sqft, bedrooms, bathrooms, age, location_score
    FROM house_prices
    WHERE price IS NULL
    ORDER BY created_at DESC
    LIMIT 1;
    """

    with engine.connect() as conn:
        df = pd.read_sql_query(query, conn)

    if df.empty:
        return {"message": "No new house records available"}

    df = df[['area_sqft', 'bedrooms', 'bathrooms', 'age', 'location_score']]
    price = model.predict(df)[0]

    return {
        "input_data": df.to_dict(orient="records")[0],
        "predicted_price": float(price)
    }
