import os
import json
import base64
import requests
import aiohttp
from dotenv import load_dotenv

# Load API key from .env file
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

async def generate_medical_report(prediction_prob, is_pneumonia, image_base64):
    """
    Sends the X-Ray image and the AI prediction to the Gemini API
    to draft a medical report. Uses raw REST API to avoid protobuf conflicts.
    """
    if not API_KEY:
        return "Error: GEMINI_API_KEY not found in .env file."
        
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={API_KEY}"
        
    # Default MIME type
    mime_type = "image/jpeg"
        
    diagnosis = "Pneumonia" if is_pneumonia else "Normal"
    confidence = prediction_prob * 100 if is_pneumonia else (1 - prediction_prob) * 100
    
    prompt = f"""
    You are an expert Chief Radiologist reviewing a chest radiograph.
    An underlying AI screening system has flagged this image for '{diagnosis}' with {confidence:.1f}% confidence.
    
    Write a formal clinical radiological report for this image. Do NOT mention that you are an AI assistant. Follow this exact medical structure:

    EXAM: Chest Radiograph (PA/AP View)
    INDICATION: Evaluate for pulmonary pathology (Pneumonia screening).
    TECHNIQUE: Single frontal view of the chest.

    FINDINGS:
    - Lungs and Pleura: [Describe the lung fields. Note any consolidations, opacities, or effusions in the provided image. If Pneumonia is suspected, explicitly describe its appearance.]
    - Heart and Mediastinum: [Describe the cardiomediastinal silhouette.]
    - Bones and Soft Tissues: [Describe the osseous structures.]

    IMPRESSION:
    1. [Primary diagnosis based on the AI flag ({diagnosis}) and your visual findings.]
    2. Clinical correlation is recommended.
    """
    
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": image_base64
                    }
                }
            ]
        }]
    }
    
    headers = {'Content-Type': 'application/json'}
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=headers, json=payload) as response:
                if response.status != 200:
                    text = await response.text()
                    return f"Error: API returned status code {response.status}\nDetails: {text}"
                
                data = await response.json()
                # Parse the response text
                if "candidates" in data and len(data["candidates"]) > 0:
                    return data["candidates"][0]["content"]["parts"][0]["text"]
                else:
                    return f"Error: Unexpected response format from API: {data}"
    except Exception as e:
        return f"Error communicating with Gemini API: {e}"
