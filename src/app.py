from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from database import save_report_to_db, get_all_reports
from model import build_model
from config import MODEL_PATH, IMAGE_SIZE
from gradcam import make_gradcam_heatmap, overlay_heatmap
from report import generate_medical_report
import numpy as np
import cv2
import base64
from datetime import datetime
import uuid
import uvicorn
import tensorflow as tf

app = FastAPI(title="AI Medical Intelligence API")

# Allow frontend to call this API (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the AI model once when the server starts
print("Loading Deep Learning Model...")
dl_model = build_model()
dl_model.load_weights(MODEL_PATH)
print("Model Loaded!")

@app.get("/")
def home():
    return {"message": "AI Medical Intelligence API is running!"}

@app.post("/predict")
async def predict(patient_name: str = Form(...), file: UploadFile = File(...)):
    """
    1. Receives image and patient data
    2. Runs AI prediction
    3. Generates Grad-CAM Base64
    4. Generates Gemini Report
    5. Saves to MongoDB
    """
    # Auto-generate a unique Patient ID
    patient_id = f"PAT-{uuid.uuid4().hex[:8].upper()}"
    
    # 1. Read Image Bytes
    contents = await file.read()
    
    # Convert bytes to numpy array for OpenCV
    nparr = np.frombuffer(contents, np.uint8)
    img_cv2 = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Preprocess for model (resize and expand dims)
    img_resized = cv2.resize(img_cv2, (IMAGE_SIZE[0], IMAGE_SIZE[1]))
    # Convert BGR to RGB (OpenCV uses BGR, Keras expects RGB)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_array = np.expand_dims(img_rgb, axis=0)
    
    # 2. Make Prediction
    preds = dl_model.predict(img_array)
    prob = float(preds[0][0])
    is_pneumonia = prob > 0.5
    prediction_label = "Pneumonia" if is_pneumonia else "Normal"
    
    # 3. Generate Grad-CAM Heatmap Base64
    heatmap = make_gradcam_heatmap(img_array, dl_model, "top_conv")
    heatmap_base64 = overlay_heatmap(img_rgb, heatmap)
    
    # Also encode the original image to Base64 to save in DB
    _, buffer = cv2.imencode('.jpg', img_cv2)
    original_base64 = base64.b64encode(buffer).decode('utf-8')
    
    # 4. Generate Medical Report using natively async Gemini API
    report = await generate_medical_report(prob, is_pneumonia, original_base64)
    
    # 5. Save everything to MongoDB
    report_data = {
        "patient_id": patient_id,
        "patient_name": patient_name,
        "original_image_base64": original_base64,
        "heatmap_image_base64": heatmap_base64,
        "prediction_label": prediction_label,
        "confidence_score": prob,
        "gemini_report": report,
        "created_at": datetime.utcnow()
    }
    
    db_id = await save_report_to_db(report_data)
    
    return {
        "status": "success",
        "id": db_id,
        "prediction": prediction_label,
        "confidence": prob,
        "report": report,
        "heatmap_base64": heatmap_base64
    }

@app.get("/history")
async def get_history():
    """Returns all past predictions from the database"""
    reports = await get_all_reports()
    return {"reports": reports}

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
