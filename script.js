
let examStarted = false;
let warningCount = 0;
let tabSwitchCount = 0;
let faceMesh;
let camera;
let examTimer;
let examStartTime;

let lookingAwayStartTime = null;
let noFaceStartTime = null;
const LOOKING_AWAY_THRESHOLD = 3000;
const NO_FACE_THRESHOLD = 2000; 

// Activity Log Array
let activityLog = [];

// DOM Elements
const videoElement = document.querySelector('.input_video');
const canvasElement = document.querySelector('.output_canvas');
const canvasCtx = canvasElement.getContext('2d');
const startBtn = document.getElementById('start-exam-btn');
const endBtn = document.getElementById('end-exam-btn');
const timerElement = document.getElementById('timer');
const warningCountElement = document.getElementById('warning-count');
const tabSwitchCountElement = document.getElementById('tab-switch-count');
const statusText = document.getElementById('status-text');
const activityLogContainer = document.getElementById('activity-log');
const warningModal = document.getElementById('warning-modal');
const cheatingModal = document.getElementById('cheating-modal');
const warningMessage = document.getElementById('warning-message');
const cheatingMessage = document.getElementById('cheating-message');
const closeModalBtn = document.getElementById('close-modal-btn');
const closeCheatingBtn = document.getElementById('close-cheating-btn');
const alarmSound = document.getElementById('alarm-sound');
let faceMeshInitialized = false;
let cameraStarted = false;

// ============================================
// MEDIAPIPE FACE MESH INITIALIZATION
// ============================================

function initializeFaceMesh() {
    faceMesh = new FaceMesh({
        locateFile: (file) => {
            return `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`;
        }
    });

    // Configure FaceMesh options
    faceMesh.setOptions({
        maxNumFaces: 2, // Detect up to 2 faces to catch cheating
        refineLandmarks: true,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
    });

    // Set callback for results
    faceMesh.onResults(onResults);

    // Initialize camera
    initializeCamera();
    faceMeshInitialized = true;
}

function initializeCamera() {
    camera = new Camera(videoElement, {
        onFrame: async () => {
            if (examStarted) {
                await faceMesh.send({ image: videoElement });
            }
        },
        width: 1280,
        height: 720
    });

    camera.start().then(() => {
        statusText.textContent = 'Camera Ready';
        cameraStarted = true;

        // Ensure canvas size matches the incoming video stream.
        function resizeCanvasToVideo() {
            const w = videoElement.videoWidth || 1280;
            const h = videoElement.videoHeight || 720;
            canvasElement.width = w;
            canvasElement.height = h;
        }

        // Resize when metadata / playback becomes available
        videoElement.addEventListener('loadedmetadata', resizeCanvasToVideo, { once: true });
        videoElement.addEventListener('playing', resizeCanvasToVideo, { once: true });

        // Try a short delay in case metadata is already available
        setTimeout(resizeCanvasToVideo, 200);
    }).catch((err) => {
        statusText.textContent = 'Camera Error — check permissions';
        console.error('Camera initialization error:', err);
        const cameraHintEl = document.getElementById('camera-hint');
        if (cameraHintEl) {
            cameraHintEl.style.display = 'block';
            cameraHintEl.textContent = 'Camera access denied or not available. Please allow camera permissions and try again.';
        }
    });
}

// ============================================
// FACE MESH RESULTS PROCESSING
// ============================================

function onResults(results) {
    // Clear canvas
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    canvasCtx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);

    if (results.multiFaceLandmarks && results.multiFaceLandmarks.length > 0) {
        // Check for multiple faces (cheating detection)
        if (results.multiFaceLandmarks.length > 1) {
            handleMultipleFaces();
        } else {
            // Single face detected - analyze gaze and head pose
            const landmarks = results.multiFaceLandmarks[0];
            
            // Draw face mesh
            drawConnectors(canvasCtx, landmarks, FACEMESH_TESSELATION, {color: '#C0C0C070', lineWidth: 1});
            drawConnectors(canvasCtx, landmarks, FACEMESH_RIGHT_EYE, {color: '#FF3030'});
            drawConnectors(canvasCtx, landmarks, FACEMESH_LEFT_EYE, {color: '#30FF30'});
            
            // Analyze gaze direction and head pose
            analyzeGazeAndPose(landmarks);
            
            // Reset no-face timer
            noFaceStartTime = null;
        }
    } else {
        // No face detected
        handleNoFace();
    }

    canvasCtx.restore();
}

// ============================================
// GAZE AND HEAD POSE ANALYSIS
// ============================================

function analyzeGazeAndPose(landmarks) {
    // Key landmark indices for head pose estimation
    const noseTip = landmarks[1];
    const leftEye = landmarks[33];
    const rightEye = landmarks[263];
    const leftMouth = landmarks[61];
    const rightMouth = landmarks[291];
    
    // Calculate head rotation (yaw - left/right)
    const eyeMidX = (leftEye.x + rightEye.x) / 2;
    const mouthMidX = (leftMouth.x + rightMouth.x) / 2;
    const yaw = noseTip.x - eyeMidX;
    
    // Calculate head tilt (pitch - up/down)
    const eyeMidY = (leftEye.y + rightEye.y) / 2;
    const pitch = noseTip.y - eyeMidY;
    
    // Thresholds for detection
    const YAW_THRESHOLD = 0.05; // Left/Right threshold
    const PITCH_UP_THRESHOLD = -0.05; // Looking up threshold
    const PITCH_DOWN_THRESHOLD = 0.08; // Looking down threshold
    
    let isLookingAway = false;
    let direction = '';
    
    // Detect looking left
    if (yaw < -YAW_THRESHOLD) {
        isLookingAway = true;
        direction = 'Looking Left';
    }
    // Detect looking right
    else if (yaw > YAW_THRESHOLD) {
        isLookingAway = true;
        direction = 'Looking Right';
    }
    // Detect looking up
    else if (pitch < PITCH_UP_THRESHOLD) {
        isLookingAway = true;
        direction = 'Looking Up';
    }
    // Detect looking down/away
    else if (pitch > PITCH_DOWN_THRESHOLD) {
        isLookingAway = true;
        direction = 'Looking Away';
    }
    
    // Handle looking away timer
    if (isLookingAway) {
        if (!lookingAwayStartTime) {
            lookingAwayStartTime = Date.now();
        } else {
            const duration = Date.now() - lookingAwayStartTime;
            if (duration >= LOOKING_AWAY_THRESHOLD) {
                triggerWarning(direction);
                lookingAwayStartTime = null; // Reset timer
            }
        }
        statusText.textContent = `⚠️ ${direction}`;
    } else {
        lookingAwayStartTime = null;
        statusText.textContent = '✓ Eyes on Screen';
    }
}

// ============================================
// VIOLATION HANDLERS
// ============================================

function handleNoFace() {
    if (!noFaceStartTime) {
        noFaceStartTime = Date.now();
    } else {
        const duration = Date.now() - noFaceStartTime;
        if (duration >= NO_FACE_THRESHOLD) {
            triggerWarning('No Face Detected');
            noFaceStartTime = null;
        }
    }
    statusText.textContent = '⚠️ No Face Detected';
}

function handleMultipleFaces() {
    triggerCheatingAlert('Multiple Faces Detected');
    statusText.textContent = '🚨 Multiple Faces!';
}

function triggerWarning(reason) {
    warningCount++;
    warningCountElement.textContent = warningCount;
    
    // Play alarm sound
    playAlarm();
    
    // Show warning modal
    warningMessage.textContent = `Warning: ${reason}. Please keep your eyes on the screen.`;
    warningModal.style.display = 'block';
    
    // Log activity
    logActivity(reason, 'warning');
}

function triggerCheatingAlert(reason) {
    warningCount += 2; // Multiple faces is more serious
    warningCountElement.textContent = warningCount;
    
    // Play alarm sound
    playAlarm();
    
    // Show cheating modal
    cheatingMessage.textContent = reason;
    cheatingModal.style.display = 'block';
    
    // Log activity
    logActivity(reason, 'critical');
}

function playAlarm() {
    // Initialize audio context on user interaction
    if (alarmSound.play) {
        alarmSound.play().catch(err => console.log('Audio play prevented:', err));
    }
}

// ============================================
// TAB SWITCHING DETECTION
// ============================================

document.addEventListener('visibilitychange', () => {
    if (examStarted && document.hidden) {
        tabSwitchCount++;
        tabSwitchCountElement.textContent = tabSwitchCount;
        
        // Show alert
        setTimeout(() => {
            alert('⚠️ TAB SWITCH DETECTED! You switched tabs during the exam. This has been logged.');
        }, 100);
        
        // Log activity
        logActivity('Tab Switch Detected', 'critical');
    }
});

// Prevent window blur (minimize/focus loss)
window.addEventListener('blur', () => {
    if (examStarted) {
        logActivity('Window Focus Lost', 'warning');
    }
});

// ============================================
// ACTIVITY LOGGING
// ============================================

function logActivity(reason, severity = 'warning') {
    const timestamp = new Date().toLocaleTimeString();
    const logEntry = {
        time: timestamp,
        reason: reason,
        severity: severity
    };
    
    activityLog.push(logEntry);
    
    // Add to UI
    const logElement = document.createElement('div');
    logElement.className = `log-entry ${severity}`;
    logElement.innerHTML = `<span class="log-time">[${timestamp}]</span> ${reason}`;
    
    activityLogContainer.insertBefore(logElement, activityLogContainer.firstChild);
    
    // Keep only last 50 logs in UI
    if (activityLogContainer.children.length > 50) {
        activityLogContainer.removeChild(activityLogContainer.lastChild);
    }
}

// ============================================
// EXAM TIMER
// ============================================

function startExamTimer() {
    examStartTime = Date.now();
    examTimer = setInterval(() => {
        const elapsed = Date.now() - examStartTime;
        const hours = Math.floor(elapsed / 3600000);
        const minutes = Math.floor((elapsed % 3600000) / 60000);
        const seconds = Math.floor((elapsed % 60000) / 1000);
        
        timerElement.textContent = 
            `${hours.toString().padStart(2, '0')}:${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
    }, 1000);
}

function stopExamTimer() {
    clearInterval(examTimer);
}

// ============================================
// EXAM CONTROL
// ============================================

startBtn.addEventListener('click', () => {
    // Ensure media systems are started during a user gesture so browsers allow camera/audio.
    if (!faceMeshInitialized) {
        initializeFaceMesh();
    }

    initAudioContext();

    // Hide the permission hint overlay when user starts
    const cameraHintEl = document.getElementById('camera-hint');
    if (cameraHintEl) cameraHintEl.style.display = 'none';

    examStarted = true;
    startBtn.disabled = true;
    endBtn.disabled = false;
    
    // Start timer
    startExamTimer();
    
    // Log start
    logActivity('Exam Started', 'info');
    statusText.textContent = 'Exam In Progress';
    
    // Full screen mode (optional)
    if (document.documentElement.requestFullscreen) {
        document.documentElement.requestFullscreen().catch(err => {
            console.log('Fullscreen not supported:', err);
        });
    }
});

endBtn.addEventListener('click', () => {
    if (confirm('Are you sure you want to end the exam?')) {
        examStarted = false;
        startBtn.disabled = false;
        endBtn.disabled = true;
        
        // Stop timer
        stopExamTimer();
        
        // Log end
        logActivity('Exam Ended', 'info');
        statusText.textContent = 'Exam Completed';
        
        // Show summary
        showExamSummary();
        
        // Exit fullscreen
        if (document.fullscreenElement) {
            document.exitFullscreen();
        }
    }
});

function showExamSummary() {
    const duration = timerElement.textContent;
    const summary = `
EXAM SUMMARY
============
Duration: ${duration}
Total Warnings: ${warningCount}
Tab Switches: ${tabSwitchCount}
Total Violations: ${activityLog.length}

This data has been logged for review.
    `;
    alert(summary);
    console.log('Activity Log:', activityLog);
}

// ============================================
// MODAL CONTROLS
// ============================================

closeModalBtn.addEventListener('click', () => {
    warningModal.style.display = 'none';
});

closeCheatingBtn.addEventListener('click', () => {
    cheatingModal.style.display = 'none';
});

// Close modal when clicking outside
window.addEventListener('click', (event) => {
    if (event.target === warningModal) {
        warningModal.style.display = 'none';
    }
    if (event.target === cheatingModal) {
        cheatingModal.style.display = 'none';
    }
});

// ============================================
// PREVENT CONTEXT MENU AND KEY SHORTCUTS
// ============================================

document.addEventListener('contextmenu', (e) => e.preventDefault());

document.addEventListener('keydown', (e) => {
    // Prevent common shortcuts during exam
    if (examStarted) {
        if (e.key === 'F12' || 
            (e.ctrlKey && e.shiftKey && e.key === 'I') ||
            (e.ctrlKey && e.shiftKey && e.key === 'J') ||
            (e.ctrlKey && e.key === 'u')) {
            e.preventDefault();
            logActivity('Attempted to open DevTools', 'critical');
        }
    }
});

// ============================================
// INITIALIZATION
// ============================================

window.addEventListener('load', () => {
    // Wait for user action to start camera and audio (Start Exam click)
    statusText.textContent = 'Click Start Exam to begin';
    logActivity('System Initialized', 'info');
});

// Prevent page reload during exam
window.addEventListener('beforeunload', (e) => {
    if (examStarted) {
        e.preventDefault();
        e.returnValue = '';
        return 'Exam is in progress. Are you sure you want to leave?';
    }
});
