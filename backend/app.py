# backend/app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from backend.preprocessing import preprocess_input
from tensorflow.keras.models import load_model
import numpy as np

app = FastAPI()

# تحميل الموديل عند التشغيل
model = load_model("best_model.keras")

# Pydantic model
class CustomerData(BaseModel):
    SeniorCitizen: int
    tenure: float
    MonthlyCharges: float
    TotalCharges: float
    gender_Male: int
    Partner_Yes: int
    Dependents_Yes: int
    PhoneService_Yes: int
    MultipleLines_No_phone_service: int
    MultipleLines_Yes: int
    InternetService_Fiber_optic: int
    InternetService_No: int
    OnlineSecurity_No_internet_service: int
    OnlineSecurity_Yes: int
    OnlineBackup_No_internet_service: int
    OnlineBackup_Yes: int
    DeviceProtection_No_internet_service: int
    DeviceProtection_Yes: int
    TechSupport_No_internet_service: int
    TechSupport_Yes: int
    StreamingTV_No_internet_service: int
    StreamingTV_Yes: int
    StreamingMovies_No_internet_service: int
    StreamingMovies_Yes: int
    Contract_One_year: int
    Contract_Two_year: int
    PaperlessBilling_Yes: int
    PaymentMethod_Credit_card_automatic: int
    PaymentMethod_Electronic_check: int
    PaymentMethod_Mailed_check: int

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(customer: CustomerData):
    X = preprocess_input(customer.dict())
    prob = model.predict(X)[0][0]
    pred = int(prob > 0.5)
    return {"prediction": pred, "probability": float(prob)}
from fastapi import FastAPI
from tensorflow.keras.models import load_model

app = FastAPI()

# تحميل الموديل
model = load_model("best_model.keras")

# Route بسيط للتجربة
@app.get("/")
def home():
    return {"message": "API is running successfully!"}

