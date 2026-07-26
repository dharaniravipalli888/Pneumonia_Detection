import os
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# MongoDB Connection String (fallback to localhost if not found in .env)
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
client = AsyncIOMotorClient(MONGO_URI)

# Select database and collection
db = client.medical_ai_db
reports_collection = db.reports

# Pydantic Schema for validation
class MedicalReportSchema(BaseModel):
    patient_id: str
    patient_name: str
    
    # Base64 encoded strings
    original_image_base64: str
    heatmap_image_base64: str
    
    # AI Predictions
    prediction_label: str
    confidence_score: float
    gemini_report: str
    
    created_at: datetime
    
async def save_report_to_db(report_data: dict):
    """
    Validates data against MedicalReportSchema and saves to MongoDB.
    """
    # Validate structure
    validated_data = MedicalReportSchema(**report_data)
    
    # Insert into database
    result = await reports_collection.insert_one(validated_data.dict())
    return str(result.inserted_id)

async def get_all_reports():
    """
    Fetches all past reports from the database.
    """
    reports = []
    cursor = reports_collection.find().sort("created_at", -1)
    async for document in cursor:
        document["_id"] = str(document["_id"])  # Convert ObjectId to string for JSON serialization
        reports.append(document)
    return reports
