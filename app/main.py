# app/main.py
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
import pandas as pd
from shapely.geometry import Polygon

from . import models, schemas, utils
from .database import SessionLocal, engine
from .data_pipelines import polygon_generator, sentinel_connector, weather_connector
from .ml import prediction

# --- Constants ---
PROVISIONAL_SCORE = 350.0
BARE_SOIL_NDVI_THRESHOLD = 0.25
KRISHI_MODEL_PATH = "model_artefacts/krishi_model.xgb"
FINANCIAL_MODEL_PATH = "model_artefacts/financial_model.xgb"

models.Base.metadata.create_all(bind=engine)
app = FastAPI(title="Krishi-Credit Score API", version="6.0.0 (Definitive Demo)")

# --- CORS MIDDLEWARE ---
origins = ["http://localhost", "http://localhost:3000", "http://localhost:5173"]
app.add_middleware(
    CORSMiddleware, allow_origins=origins, allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()

def preprocess_financial_features(request_data: schemas.ScoreRequest) -> dict:
    financial_data = {
        'age': request_data.age, 'education_level': request_data.education_level,
        'land_acres': request_data.land_acres, 'land_ownership': request_data.land_ownership,
        'crop_type': request_data.crop_type, 'annual_farm_income': request_data.annual_farm_income,
        'off_farm_income': request_data.off_farm_income, 'existing_loans_amount': request_data.existing_loans_amount,
        'household_size': request_data.household_size
    }
    df = pd.DataFrame([financial_data])
    df['total_household_income'] = df['annual_farm_income'] + df['off_farm_income']
    df['household_size'] = df['household_size'].replace(0, 1)
    df['total_household_income'] = df['total_household_income'].replace(0, 1)
    df['income_per_person'] = df['total_household_income'] / df['household_size']
    df['loan_to_income_ratio'] = df['existing_loans_amount'] / df['total_household_income']
    df_processed = pd.get_dummies(df, columns=['education_level', 'land_ownership', 'crop_type'], drop_first=True)
    return df_processed.to_dict(orient='records')[0]

@app.post("/generate-hybrid-score", response_model=schemas.ScoreResponse, tags=["Hybrid Scoring"])
def generate_hybrid_score(request: schemas.ScoreRequest, db: Session = Depends(get_db)):
    
    # 1. Parse Coords and Generate Farm Polygon
    try:
        lat_dd = utils.parse_dms_to_dd(request.latitude)
        lon_dd = utils.parse_dms_to_dd(request.longitude)
        polygon_coords_list = polygon_generator.generate_farm_polygon(lat=lat_dd, lon=lon_dd, acres=request.land_acres)
        polygon_coords = polygon_coords_list[0]
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 2. Fetch Snapshot Data
    satellite_data = sentinel_connector.get_snapshot_ndvi(polygon_coords)
    
    # 3. Determine Krishi Score (Provisional or ML)
    krishi_score: float
    if satellite_data.get("avg_ndvi", 0) < BARE_SOIL_NDVI_THRESHOLD:
        krishi_score = PROVISIONAL_SCORE
        score_type = "provisional_uncultivated_land"
    else:
        score_type = "ml_generated"
        weather_data = weather_connector.get_weather_data(lat=lat_dd, lon=lon_dd, start_date=(datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d"), end_date=datetime.now().strftime("%Y-%m-%d"))
        
        feature_dict = {
            "total_rainfall_last_12m": weather_data.get("total_rainfall_mm", 0),
            "avg_temp_last_12m": weather_data.get("avg_temperature_celsius", 0),
            "avg_ndvi_last_12m": satellite_data.get("avg_ndvi", 0),
            "farm_size_acres": request.land_acres
        }
        
        krishi_score = prediction.predict_krishi_score(KRISHI_MODEL_PATH, feature_dict)

    # 4. Get Financial Score
    financial_features = preprocess_financial_features(request)
    financial_score = prediction.predict_financial_score(FINANCIAL_MODEL_PATH, financial_features)

    # 5. Combine, Save, and Return
    final_score = round((0.7 * krishi_score) + (0.3 * financial_score), 2)
    
    new_farmer = models.Farmer(name=request.farmer_name, phone_number=request.phone_number)
    db.add(new_farmer)
    db.commit()
    db.refresh(new_farmer)
    
    new_farm_parcel = models.FarmParcel(location=f'POLYGON(( {", ".join([f"{lon} {lat}" for lon, lat in polygon_coords])} ))', owner=new_farmer)
    db.add(new_farm_parcel)
    db.commit()

    new_credit_score = models.CreditScore(score=final_score, farmer_id=new_farmer.id)
    db.add(new_credit_score)
    db.commit()

    print(f"Success: Farmer ID {new_farmer.id}, Krishi Score: {krishi_score}, Financial Score: {financial_score}, Final Hybrid Score: {final_score}")

    return { "farmer_id": new_farmer.id, "krishi_score": final_score, "generated_at": datetime.now(), "score_type": score_type }