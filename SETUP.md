# Advanced AI Medical Intelligence Platform - Setup Guide

This guide provides step-by-step instructions to set up, configure, and run the AI Medical Intelligence Platform (Pneumonia Detection) locally or in a cloud environment.

## Prerequisites
Before you begin, ensure you have the following installed:
- **Python 3.10.x** (Required for TensorFlow 2.10.0 compatibility)
- **Git**
- **MongoDB Atlas** account (or local MongoDB Community Server)
- **Google AI Studio** API Key (for Gemini)

---

## 1. Clone the Repository
```bash
git clone https://github.com/Praveenkumar753/pneumonia_detection.git
cd pneumonia_detection
```

## 2. Environment Setup
It is highly recommended to use a virtual environment to prevent dependency conflicts (specifically with NumPy and TensorFlow).

**Windows:**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3.10 -m venv venv
source venv/bin/activate
```

## 3. Install Dependencies
Install all required libraries using the curated `requirements.txt` file. This file explicitly pins `tensorflow==2.10.0` and `numpy<2.0.0` to ensure stable CPU/GPU execution without crashes.

```bash
cd src
pip install -r requirements.txt
```

## 4. Environment Variables (.env)
Create a `.env` file inside the `src/` directory with the following variables:

```env
# Google Gemini API Key for Generative Clinical Reports
GEMINI_API_KEY=your_google_api_key_here

# MongoDB Connection String (Local or Atlas)
# NOTE: If your network blocks DNS SRV lookups, use the explicit legacy connection string.
MONGO_URI=mongodb://localhost:27017 
```

## 5. Running the Backend (FastAPI)
The backend is built with FastAPI and runs fully asynchronously.

```bash
cd src
python app.py
```
*The server will start on `http://0.0.0.0:8000`. You can view the automatic Swagger API documentation at `http://localhost:8000/docs`.*

## 6. Running the Frontend
The frontend is built using zero-dependency Vanilla HTML/CSS/JS. It does not require Node.js or npm.

1. Open the `frontend/` directory.
2. Simply double-click `index.html` to open it in any modern web browser (Chrome, Edge, Safari).
3. Ensure the backend is running so the frontend can successfully fetch data from the API.

---

## Deployment (Docker & Render)
This project includes a `Dockerfile` and a `.python-version` file configured for seamless deployment on platforms like Render or AWS.

1. Create a Web Service on Render linked to your repository.
2. Set the Environment Variable `PYTHON_VERSION` to `3.10.11` in the Render dashboard.
3. Set the Start Command to: `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Add your `GEMINI_API_KEY` and `MONGO_URI` as secret environment variables.
