/**
 * Face Recognition Interface Controller
 */

// Constants and State
let model = null;
let isStreaming = false;
let stream = null;

// DOM Elements
const video = document.getElementById('webcam');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const btnToggle = document.getElementById('btn-toggle-camera');
const statusIndicator = document.getElementById('status-indicator');
const personNameEl = document.getElementById('person-name');
const confidenceEl = document.getElementById('confidence-level');

// Configuration
const CONFIG = {
    camera: {
        width: 640,
        height: 480,
        facingMode: 'user'
    },
    modelUrl: './model.json',
    classLabels: ['Karol', 'Sebas'], // 0=Karol, 1=Sebas
    threshold: 0.5 // Threshold for binary classification
};

// --- Initialization ---

async function init() {
    console.log("Initializing Application...");

    try {
        await setupCamera(); // Setup camera first to have video ready
        await loadModel();
        startPredictionLoop();
    } catch (error) {
        console.error("Initialization Error:", error);
        statusIndicator.className = "indicator unknown";
        if (error.name === 'NotAllowedError' || error.message.includes('Permission denied')) {
            personNameEl.textContent = "Permiso cámara denegado";
            confidenceEl.textContent = "Habilita la cámara en el navegador";
            alert("Por favor permite el acceso a la cámara en tu navegador.");
        } else {
            personNameEl.textContent = "Error";
            confidenceEl.textContent = "Ver consola";
            alert("Error: " + error.message);
        }
    }

    // Event Listeners
    btnToggle.addEventListener('click', toggleCamera);
}

// --- TensorFlow.js Model ---

async function loadModel() {
    console.log("Loading Model from:", CONFIG.modelUrl);
    personNameEl.textContent = "Cargando Modelo...";
    try {
        // Load the model
        model = await tf.loadLayersModel(CONFIG.modelUrl);
        console.log("Model loaded successfully.");

        // Warmup the model
        const dummyInput = tf.zeros([1, 100, 100, 1]); // Updated for 100x100 grayscale
        model.predict(dummyInput).dispose();
        dummyInput.dispose();

        console.log("Model warmed up.");
        personNameEl.textContent = "Modelo Listo";

    } catch (error) {
        console.error("Failed to load model:", error);
        throw new Error("No se pudo cargar el modelo. Asegúrate de que todos los archivos .bin estén presentes. " + error.message);
    }
}

// --- Camera Handling ---

async function setupCamera() {
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                'audio': false,
                'video': {
                    width: { ideal: CONFIG.camera.width },
                    height: { ideal: CONFIG.camera.height }
                }
            });
            video.srcObject = stream;

            return new Promise((resolve) => {
                video.onloadedmetadata = () => {
                    resolve(video);
                };
            });
        } catch (error) {
            console.error("Error accessing webcam:", error);
            throw error;
        }
    } else {
        throw new Error("Browser API navigator.mediaDevices.getUserMedia not available");
    }
}

function toggleCamera() {
    if (isStreaming) {
        stopCamera();
    } else {
        setupCamera().then(() => {
            isStreaming = true;
            btnToggle.textContent = "Detener Cámara";
            statusIndicator.className = "indicator scanning";
            startPredictionLoop();
        });
    }
}

function stopCamera() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    video.srcObject = null;
    isStreaming = false;
    btnToggle.textContent = "Iniciar Cámara";
    statusIndicator.className = "indicator unknown";
    personNameEl.textContent = "Detenido";
    confidenceEl.textContent = "---";
}

// --- Main Loop ---

async function startPredictionLoop() {
    isStreaming = true;

    // Adjust canvas size to match video
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    while (isStreaming && model) {
        // Check if video is ready
        if (video.readyState === 4) {
            const tfImg = tf.tidy(() => {
                // Get image from video - 1 CHANNEL (Grayscale) for new model
                const img = tf.browser.fromPixels(video, 1);

                // Resize to model expected shape [100, 100]
                const resized = tf.image.resizeBilinear(img, [100, 100]);

                // Expand dims to get [1, 100, 100, 1]
                const expanded = resized.expandDims(0);

                // Normalize to 0-1
                return expanded.div(255.0);
            });

            try {
                const prediction = await model.predict(tfImg);
                const data = await prediction.data();
                const prob = data[0]; // Binary output (0 to 1)

                // Binary Classification Logic
                // 0 = Karol, 1 = Sebas

                let label, confidence, isAccessGranted;

                if (prob < 0.5) {
                    label = CONFIG.classLabels[0]; // Karol
                    confidence = ((1 - prob) * 100).toFixed(1);
                    isAccessGranted = true; // Karol gets access (Green)
                } else {
                    label = CONFIG.classLabels[1]; // Sebas
                    confidence = (prob * 100).toFixed(1);
                    isAccessGranted = false; // Sebas denied access (Red)
                }

                // Pass true/false for isKnown to trigger Green/Red UI
                updateUI(label, confidence, isAccessGranted);

                // Clean up tensors
                prediction.dispose();
            } catch (err) {
                console.error("Prediction error:", err);
            }

            tfImg.dispose();
        }

        await tf.nextFrame();
    }
}

// --- UI Updates ---

function updateUI(name, confidence, isAccessGranted) {
    if (isAccessGranted) {
        // Access Granted (Karol)
        personNameEl.textContent = "Acceso Permitido: " + name;
        statusIndicator.className = "indicator known"; // Green
        personNameEl.style.color = "#00ff88";
    } else {
        // Access Denied (Sebas)
        personNameEl.textContent = "Acceso Denegado: " + name;
        statusIndicator.className = "indicator unknown"; // Red
        personNameEl.style.color = "#ff0055";
    }

    confidenceEl.textContent = `Confianza: ${confidence}%`;

    // Visual feedback on the video border
    if (isAccessGranted) {
        video.parentElement.style.boxShadow = "0 0 20px #00ff88"; // Green glow
    } else {
        video.parentElement.style.boxShadow = "0 0 20px #ff0055"; // Red glow
    }

    // Reset glow after a short delay
    setTimeout(() => {
        video.parentElement.style.boxShadow = "10px 10px 20px var(--shadow-dark), -5px -5px 15px var(--shadow-light)";
    }, 500);
}

// Start the app
window.addEventListener('load', init);
