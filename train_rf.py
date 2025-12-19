from sqlalchemy import create_engine
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
import sklearn

print("Training with sklearn version:", sklearn.__version__)

engine = create_engine(
    "postgresql+psycopg2://postgres:sandeep%4010@localhost:5432/realestate_ml"
)

df = pd.read_sql_query(
    "SELECT area_sqft, bedrooms, bathrooms, age, location_score, price "
    "FROM house_prices WHERE price IS NOT NULL",
    engine
)

X = df[['area_sqft', 'bedrooms', 'bathrooms', 'age', 'location_score']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

joblib.dump(model, "house_price_rf_model.pkl")
print("Model saved successfully")
