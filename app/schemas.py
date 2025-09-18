# app/schemas.py
from pydantic import BaseModel, Field
from typing import List, Tuple
import datetime
from typing import Union

# --- Request Models (Input to the API) ---

class ScoreResponse(BaseModel):
    """
    The data sent back to the client after a score is generated.
    """
    farmer_id: int
    krishi_score: float
    generated_at: datetime.datetime
    score_type: str = Field(..., example="ml_generated") # Add this line

    class Config:
        from_attributes = True
        

class ScoreRequest(BaseModel):
    """
    The COMBINED data required to generate a new hybrid score.
    """
    # --- Geospatial Fields ---
    farmer_name: str = Field(..., example="Ravi Kumar")
    phone_number: str = Field(..., example="9876543210")
    

    # --- Financial & Application Fields ---
    age: int = Field(..., example=42)
    education_level: str = Field(..., example="Graduate")
    land_acres: float = Field(..., example=5.5)
    land_ownership: str = Field(..., example="Owned")
    latitude: Union[float, str] = Field(..., example="12° 45' 55.69\" N")
    longitude: Union[float, str] = Field(..., example="77° 34' 4.8\" E")
    farming_since_year: int = Field(..., example=2018)
    crop_type: str = Field(..., example="Wheat")
    annual_farm_income: int = Field(..., example=600000)
    off_farm_income: int = Field(..., example=50000)
    existing_loans_amount: int = Field(..., example=100000)
    household_size: int = Field(..., example=4)


# --- Response Models (Output from the API) ---

class ScoreResponse(BaseModel):
    """
    The data sent back to the client after a score is generated.
    This is the model for the response body.
    """
    farmer_id: int
    krishi_score: float
    generated_at: datetime.datetime
    
    class Config:
        # This allows Pydantic to work with SQLAlchemy ORM objects
        from_attributes = True