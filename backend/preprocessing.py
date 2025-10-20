# backend/preprocessing.py

def preprocess_input(data: dict):
    """
    data: dict with feature names and values
    return: processed numpy array ready for model.predict
    """
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    import joblib

    # تحويل dict لـ DataFrame
    df = pd.DataFrame([data])

    # تحميل الـscaler
    scaler = joblib.load("models/scaler.pkl")  # أو المسار الصح على جهازك

    # افترض كل الـfeatures موجودة في نفس ترتيب التدريب
    X_scaled = scaler.transform(df.values)
    return X_scaled
