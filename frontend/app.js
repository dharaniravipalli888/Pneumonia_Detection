// API Base URL - Change this to your Render URL later if deploying the frontend separately
const API_URL = "http://127.0.0.1:8000";

// DOM Elements
const navScan = document.getElementById('btn-scan');
const navHistory = document.getElementById('btn-history');
const sectionUpload = document.getElementById('upload-section');
const sectionHistory = document.getElementById('history-section');

const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const previewArea = document.getElementById('preview-area');
const imagePreview = document.getElementById('image-preview');
const fileName = document.getElementById('file-name');
const btnAnalyze = document.getElementById('btn-analyze');
const patientNameInput = document.getElementById('patient-name');

const loadingState = document.getElementById('loading-state');
const resultsArea = document.getElementById('results-area');
const resultSummary = document.getElementById('result-summary');
const resultHeatmap = document.getElementById('result-heatmap');
const resultReport = document.getElementById('result-report');
const btnNewScan = document.getElementById('btn-new-scan');

// Modal Elements
const historyModal = document.getElementById('history-modal');
const modalClose = document.getElementById('modal-close');
const modalPatientName = document.getElementById('modal-patient-name');
const modalDateBadge = document.getElementById('modal-date-badge');
const modalHeatmap = document.getElementById('modal-heatmap');
const modalReport = document.getElementById('modal-report');

let currentFile = null;
let currentHistoryData = []; // Store history to access details on click

// --- Navigation Logic ---
navScan.addEventListener('click', () => {
    navScan.classList.add('active');
    navHistory.classList.remove('active');
    sectionUpload.classList.remove('hidden-section');
    sectionHistory.classList.add('hidden-section');
});

navHistory.addEventListener('click', () => {
    navHistory.classList.add('active');
    navScan.classList.remove('active');
    sectionUpload.classList.add('hidden-section');
    sectionHistory.classList.remove('hidden-section');
    fetchHistory(); // Load history when clicked
});

// --- Drag & Drop Logic ---
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
        handleFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        showToast("Please upload a valid image file.");
        return;
    }
    
    currentFile = file;
    fileName.textContent = file.name;
    
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        dropZone.classList.add('hidden');
        previewArea.classList.remove('hidden');
    };
    reader.readAsDataURL(file);
}

// --- Analyze Logic ---
btnAnalyze.addEventListener('click', async () => {
    const patientName = patientNameInput.value.trim();
    if (!patientName) {
        showToast("Please enter a patient name.");
        return;
    }
    if (!currentFile) {
        showToast("Please upload an image.");
        return;
    }

    // Prepare UI for loading
    previewArea.classList.add('hidden');
    loadingState.classList.remove('hidden');
    patientNameInput.disabled = true;

    // Prepare FormData
    const formData = new FormData();
    formData.append("patient_name", patientName);
    formData.append("file", currentFile);

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`Server Error: ${response.status}`);
        }

        const data = await response.json();
        displayResults(data, patientName);
    } catch (error) {
        showToast("Analysis failed. Make sure the server is running.");
        console.error(error);
        // Revert UI on error
        loadingState.classList.add('hidden');
        previewArea.classList.remove('hidden');
        patientNameInput.disabled = false;
    }
});

function displayResults(data, patientName) {
    loadingState.classList.add('hidden');
    resultsArea.classList.remove('hidden');

    const isPneumonia = data.prediction === "Pneumonia";
    const confidencePercent = (data.confidence * 100).toFixed(1);
    
    // Style summary based on result
    resultSummary.className = 'glass-card result-summary ' + (isPneumonia ? 'danger' : 'success');
    resultSummary.innerHTML = `
        <h2 style="color: ${isPneumonia ? 'var(--danger)' : 'var(--success)'}">${data.prediction}</h2>
        <p><strong>Patient:</strong> ${patientName} | <strong>Confidence:</strong> ${confidencePercent}%</p>
    `;

    // Display Base64 Heatmap
    resultHeatmap.src = `data:image/jpeg;base64,${data.heatmap_base64}`;

    // Display Report
    resultReport.textContent = data.report;
}

btnNewScan.addEventListener('click', () => {
    // Reset state
    currentFile = null;
    patientNameInput.value = '';
    patientNameInput.disabled = false;
    resultsArea.classList.add('hidden');
    previewArea.classList.add('hidden');
    dropZone.classList.remove('hidden');
    fileInput.value = '';
});

// --- History Logic ---
async function fetchHistory() {
    const historyList = document.getElementById('history-list');
    historyList.innerHTML = '<div class="spinner" style="margin-top: 2rem;"></div>';
    
    try {
        const response = await fetch(`${API_URL}/history`);
        if (!response.ok) throw new Error("Failed to fetch history");
        
        const data = await response.json();
        currentHistoryData = data.reports;
        
        if (currentHistoryData.length === 0) {
            historyList.innerHTML = '<p class="subtitle" style="text-align:center;">No history records found.</p>';
            return;
        }

        historyList.innerHTML = '';
        currentHistoryData.forEach((report, index) => {
            const isPneumonia = report.prediction_label === "Pneumonia";
            const date = new Date(report.created_at).toLocaleDateString();
            
            // Create item dynamically to attach listener easily
            const itemDiv = document.createElement('div');
            itemDiv.className = 'history-item';
            itemDiv.innerHTML = `
                <div class="history-info">
                    <h4>${report.patient_name}</h4>
                    <p>ID: ${report.patient_id} | Date: ${date}</p>
                </div>
                <div class="history-badge ${isPneumonia ? 'badge-pneumonia' : 'badge-normal'}">
                    ${report.prediction_label}
                </div>
            `;
            
            // Open modal on click
            itemDiv.addEventListener('click', () => openHistoryModal(index));
            historyList.appendChild(itemDiv);
        });
    } catch (error) {
        historyList.innerHTML = '<p class="subtitle" style="text-align:center; color: var(--danger);">Failed to load history.</p>';
        console.error(error);
    }
}

function openHistoryModal(index) {
    const report = currentHistoryData[index];
    const isPneumonia = report.prediction_label === "Pneumonia";
    const date = new Date(report.created_at).toLocaleDateString();

    modalPatientName.textContent = report.patient_name;
    modalDateBadge.innerHTML = `ID: ${report.patient_id} | ${date} | <strong style="color: ${isPneumonia ? 'var(--danger)' : 'var(--success)'}">${report.prediction_label}</strong>`;
    
    modalHeatmap.src = `data:image/jpeg;base64,${report.heatmap_image_base64}`;
    modalReport.textContent = report.gemini_report;

    historyModal.classList.remove('hidden');
}

// Close Modal
modalClose.addEventListener('click', () => {
    historyModal.classList.add('hidden');
});

// Close modal when clicking outside
historyModal.addEventListener('click', (e) => {
    if (e.target === historyModal) {
        historyModal.classList.add('hidden');
    }
});

// --- Utils ---
function showToast(message) {
    const toast = document.getElementById('toast');
    toast.textContent = message;
    toast.classList.add('show');
    setTimeout(() => {
        toast.classList.remove('show');
    }, 3000);
}
