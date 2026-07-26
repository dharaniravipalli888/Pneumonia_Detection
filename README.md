# Advanced AI Medical Intelligence Platform ⚕️

An end-to-end AI medical application designed to automate the screening of chest radiographs (X-Rays) for Pneumonia. 

This project was built to fulfill the requirements of the **AI/ML Engineer** technical evaluation, demonstrating proficiency across Deep Learning, Explainable AI (XAI), Large Language Models (LLMs), Backend API Development, and Modern Frontend Architecture.

---

## 🎯 Evaluation Criteria Checklist & Implementation

Here is how this project addresses every specific requirement from the assignment:

### 1. Deep Learning Model Performance
- **Model:** Transfer Learning via `EfficientNetB0` (Pre-trained on ImageNet).
- **Implementation:** EfficientNet was chosen for its optimal balance of high accuracy and extremely low parameter count, making inference fast and lightweight for cloud deployment.
- **Pipeline:** Images are processed, resized to 224x224, and passed through the frozen base model and a custom dense classification head.

### 2. Explainable AI (Grad-CAM / XAI)
- **Implementation:** The system does not act as a "black box." A custom Gradient-weighted Class Activation Mapping (Grad-CAM) algorithm is implemented from scratch using TensorFlow `GradientTape`.
- **Output:** It computes the gradients of the target class with respect to the feature maps of the `top_conv` layer, producing a transparent, color-coded heatmap overlay highlighting the exact pulmonary regions (opacities) the AI focused on.

### 3. LLM Integration (Generative AI)
- **Model:** Google Gemini (`gemini-flash-latest`).
- **Implementation:** Integrated via natively asynchronous REST API calls (`aiohttp`). 
- **Prompt Engineering:** The LLM uses the raw prediction data, statistical confidence, and visual heatmap insights to generate a strictly formatted, highly professional clinical radiology report (Exam, Indication, Findings, Impression).

### 4. API Development (FastAPI)
- **Framework:** FastAPI (Python).
- **Architecture:** The backend is fully asynchronous. Heavy CPU-bound tasks (TensorFlow Inference and Grad-CAM generation) are intelligently offloaded to background threads using `run_in_threadpool`. This prevents the Global Interpreter Lock (GIL) from freezing the server, allowing massive concurrency.
- **Endpoints:** `/predict` (File upload & processing) and `/history` (Database retrieval).

### 5. Database Design & Management
- **Database:** MongoDB Atlas (NoSQL).
- **Implementation:** Handled via the `motor` asynchronous driver. 
- **Schema:** A flexible schema design that seamlessly stores dynamic JSON clinical reports alongside heavy Base64 string encoded images and heatmaps.

### 6. Web Application (Frontend)
- **Tech Stack:** Vanilla HTML5, CSS3, JavaScript (Zero Node.js dependency for maximum performance).
- **Design System:** A premium, modern "Light Theme Glassmorphism" aesthetic built specifically for clinical hospital environments. 
- **UX Features:** Drag-and-drop uploads, animated AI loading states, and an interactive History dashboard with modal overlays.

### 7. Deployment & Best Practices
- **Docker:** Contains a lightweight `Dockerfile` for containerization.
- **Environment Management:** Uses `.env` for secrets (Gemini Key, MongoDB URI) and a curated `requirements.txt` specifically pinning `numpy<2` and `tensorflow==2.10.0` for stable cloud execution.
- **Platform:** Configured for seamless deployment on Render using the `.python-version` file.

---

## ⚙️ Setup & Installation Instructions

### 1. Clone & Environment
```bash
git clone https://github.com/dharaniravipalli888/Pneumonia_Detection.git
cd Pneumonia_Detection
python -m venv venv
.\venv\Scripts\activate  # (Windows)
```

### 2. Install Dependencies
```bash
cd src
pip install -r requirements.txt
```

### 3. Configure `.env`
Create a `.env` file in the `src/` folder:
```env
GEMINI_API_KEY=your_gemini_api_key
MONGO_URI=mongodb://localhost:27017  # Or your MongoDB Atlas URI
```

### 4. Run the Platform
Open two terminals.

**Terminal 1 (Backend):**
```bash
cd src
python app.py
```
*(Swagger UI automatically generated at `http://localhost:8000/docs`)*

**Terminal 2 (Frontend):**
Simply navigate to the `frontend/` folder and double click `index.html` in your browser!
