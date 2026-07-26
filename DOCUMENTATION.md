# Architecture & Documentation
**Advanced AI Medical Intelligence Platform**

## 1. Project Overview
This project is an end-to-end AI medical application designed to automate the screening of chest radiographs (X-Rays) for Pneumonia. It leverages Deep Learning for disease classification, Explainable AI (XAI) for visual transparency, and Large Language Models (LLMs) for generating professional clinical reports. 

## 2. Technology Stack
- **Deep Learning**: TensorFlow 2.10.0 / Keras
- **Computer Vision**: OpenCV (`cv2`)
- **Explainable AI**: Grad-CAM (Gradient-weighted Class Activation Mapping)
- **Generative AI**: Google Gemini (`gemini-flash-latest`) via REST API
- **Backend**: FastAPI (Python) with `aiohttp` and `run_in_threadpool` for non-blocking concurrency
- **Database**: MongoDB (NoSQL) with `motor` (Async Driver)
- **Frontend**: Vanilla HTML5, CSS3 (Glassmorphism Light Theme), Vanilla JavaScript
- **Deployment**: Docker ready

---

## 3. Core AI Modules

### 3.1 Deep Learning Classification (`model.py`)
- **Architecture**: EfficientNetB0 (Transfer Learning)
- **Why EfficientNet?**: It provides state-of-the-art accuracy while maintaining a highly optimized parameter count, making it extremely efficient for inference in production environments.
- **Input Pipeline**: Images are resized to 224x224 and converted to RGB tensors before being fed into the network.

### 3.2 Explainable AI (XAI) / Grad-CAM (`gradcam.py`)
- **Purpose**: Medical AI systems must not act as "black boxes." 
- **Implementation**: We compute the gradients of the target class with respect to the feature map activations of the last convolutional layer (`top_conv`). This generates a heatmap highlighting the exact regions of the lung (e.g., opacities, consolidations) that the model focused on to make its prediction.
- **Output**: An overlaid visual map returned to the frontend as a Base64 string.

### 3.3 Generative AI Clinical Reports (`report.py`)
- **Model**: `gemini-flash-latest`
- **Implementation**: Natively asynchronous REST API calls using `aiohttp` to prevent main-thread blocking.
- **Prompt Engineering**: The LLM is explicitly instructed via systemic prompts to adopt the persona of a Chief Radiologist. It uses the visual data from the X-Ray and the statistical data from the EfficientNet model to draft a strictly structured medical report (EXAM, INDICATION, FINDINGS, IMPRESSION).

---

## 4. Software Engineering Architecture

### 4.1 Asynchronous FastAPI Backend (`app.py`)
To ensure the backend is **Production-Grade** and capable of handling high concurrency:
- **I/O Bound Tasks**: MongoDB inserts (`motor`) and Gemini API requests (`aiohttp`) are fully asynchronous using `async/await`.
- **CPU Bound Tasks**: The heavy TensorFlow inference (`dl_model.predict`) and Grad-CAM generation are deliberately offloaded to background threads using FastAPI's `run_in_threadpool`. This prevents the Python Global Interpreter Lock (GIL) from freezing the server, allowing multiple users to upload X-Rays simultaneously.

### 4.2 Database Design (`database.py`)
- **MongoDB**: Chosen for its flexible schema, making it ideal for storing large, unstructured Base64 image strings and nested JSON reports.
- **Schema Validation**: Enforced at the application level using `pydantic`.
- **Collection**: `pneumonia_db.reports` stores the auto-generated Patient ID, prediction label, confidence score, raw image, heatmap, and the Gemini clinical report.

### 4.3 Frontend Design (`frontend/`)
- **Aesthetic**: Built using a modern "Light Theme Glassmorphism" design system to convey a clinical, premium, and trustworthy hospital dashboard environment.
- **UX**: Drag-and-drop file upload, immediate visual feedback (spinners), and an interactive History tab where previous scans can be clicked to open a detailed modal overlay containing the historical report and heatmap.
