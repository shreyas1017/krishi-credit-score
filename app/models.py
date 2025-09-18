# app/models.py
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.ext.declarative import declarative_base
from geoalchemy2 import Geometry
import datetime

Base = declarative_base()

class Farmer(Base):
    __tablename__ = "farmers"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    phone_number = Column(String, unique=True, index=True)

    # Relationships
    farm_parcels = relationship("FarmParcel", back_populates="owner")
    credit_scores = relationship("CreditScore", back_populates="farmer")


class FarmParcel(Base):
    __tablename__ = "farm_parcels"

    id = Column(Integer, primary_key=True, index=True)
    # The location field will store the farm's boundary as a Polygon
    location = Column(Geometry(geometry_type='POLYGON', srid=4326))
    farmer_id = Column(Integer, ForeignKey("farmers.id"))

    # Relationship
    owner = relationship("Farmer", back_populates="farm_parcels")


class CreditScore(Base):
    __tablename__ = "credit_scores"

    id = Column(Integer, primary_key=True, index=True)
    score = Column(Float, index=True)
    generated_at = Column(DateTime, default=datetime.datetime.utcnow)
    farmer_id = Column(Integer, ForeignKey("farmers.id"))

    # Relationship
    farmer = relationship("Farmer", back_populates="credit_scores")