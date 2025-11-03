// Tab switching
function showTab(tabName) {
    // Hide all tabs
    const tabs = document.querySelectorAll('.tab-content');
    tabs.forEach(tab => tab.classList.remove('active'));

    // Remove active from all buttons
    const buttons = document.querySelectorAll('.tab-button');
    buttons.forEach(btn => btn.classList.remove('active'));

    // Show selected tab
    document.getElementById(tabName).classList.add('active');

    // Add active to clicked button
    event.target.classList.add('active');

    // Stop camera if switching away from live tab
    if (tabName !== 'live') {
        stopCamera();
    }
}

// Image preview for enrollment
document.getElementById('enrollImage').addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            const preview = document.getElementById('enrollPreview');
            preview.src = e.target.result;
            preview.style.display = 'block';
        };
        reader.readAsDataURL(file);
    }
});

// Image preview for recognition
document.getElementById('recognizeImage').addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            const preview = document.getElementById('recognizePreview');
            preview.src = e.target.result;
            preview.style.display = 'block';
        };
        reader.readAsDataURL(file);
    }
});

// Enroll form submission
document.getElementById('enrollForm').addEventListener('submit', async function(e) {
    e.preventDefault();

    const name = document.getElementById('enrollName').value;
    const imageFile = document.getElementById('enrollImage').files[0];

    const formData = new FormData();
    formData.append('name', name);
    formData.append('image', imageFile);

    const resultDiv = document.getElementById('enrollResult');
    resultDiv.textContent = 'Processing...';
    resultDiv.className = 'result';
    resultDiv.style.display = 'block';

    try {
        const response = await fetch('/enroll', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            resultDiv.textContent = data.message;
            resultDiv.className = 'result success';
            document.getElementById('enrollForm').reset();
            document.getElementById('enrollPreview').style.display = 'none';
        } else {
            resultDiv.textContent = 'Error: ' + data.message;
            resultDiv.className = 'result error';
        }
    } catch (error) {
        resultDiv.textContent = 'Error: ' + error.message;
        resultDiv.className = 'result error';
    }
});

// Recognize form submission
document.getElementById('recognizeForm').addEventListener('submit', async function(e) {
    e.preventDefault();

    const imageFile = document.getElementById('recognizeImage').files[0];

    const formData = new FormData();
    formData.append('image', imageFile);

    const resultDiv = document.getElementById('recognizeResult');
    resultDiv.textContent = 'Processing...';
    resultDiv.className = 'result';
    resultDiv.style.display = 'block';

    try {
        const response = await fetch('/recognize', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            let html = '<div class="recognition-result"><h3>Recognition Results:</h3>';
            data.faces.forEach((face, index) => {
                html += `<div class="face-result">
                    <strong>Face ${index + 1}:</strong> ${face.name}
                    ${face.confidence !== 'N/A' ? `(Confidence: ${face.confidence})` : ''}
                </div>`;
            });
            html += '</div>';
            resultDiv.innerHTML = html;
            resultDiv.className = 'result success';
        } else {
            resultDiv.textContent = 'Error: ' + data.message;
            resultDiv.className = 'result error';
        }
    } catch (error) {
        resultDiv.textContent = 'Error: ' + error.message;
        resultDiv.className = 'result error';
    }
});

// Camera selection
async function selectCamera(index) {
    try {
        // Stop current camera if running
        stopCamera();

        const response = await fetch(`/set_camera/${index}`, {
            method: 'POST'
        });

        const data = await response.json();

        if (data.success) {
            // Update status text
            document.getElementById('cameraStatus').textContent = `Current: Camera ${index}`;

            // Remove highlight from all camera buttons
            for (let i = 0; i < 3; i++) {
                const btn = document.getElementById(`camBtn${i}`);
                if (btn) {
                    btn.classList.remove('btn-selected');
                }
            }

            // Add highlight to selected button
            const selectedBtn = document.getElementById(`camBtn${index}`);
            if (selectedBtn) {
                selectedBtn.classList.add('btn-selected');
            }
        }
    } catch (error) {
        alert('Error selecting camera: ' + error.message);
    }
}

// Live camera functions
function startCamera() {
    const videoFeed = document.getElementById('videoFeed');
    const placeholder = document.getElementById('videoPlaceholder');
    const startBtn = document.getElementById('startCamera');
    const stopBtn = document.getElementById('stopCamera');

    videoFeed.src = '/video_feed?' + new Date().getTime(); // Add timestamp to prevent caching
    videoFeed.style.display = 'block';
    placeholder.style.display = 'none';
    startBtn.style.display = 'none';
    stopBtn.style.display = 'inline-block';
}

function stopCamera() {
    const videoFeed = document.getElementById('videoFeed');
    const placeholder = document.getElementById('videoPlaceholder');
    const startBtn = document.getElementById('startCamera');
    const stopBtn = document.getElementById('stopCamera');

    fetch('/stop_camera', { method: 'POST' });

    videoFeed.src = '';
    videoFeed.style.display = 'none';
    placeholder.style.display = 'block';
    startBtn.style.display = 'inline-block';
    stopBtn.style.display = 'none';
}

// Load enrolled faces
async function loadFaces() {
    const facesList = document.getElementById('facesList');
    facesList.innerHTML = '<p>Loading...</p>';

    try {
        const response = await fetch('/list_faces');
        const data = await response.json();

        if (data.names.length === 0) {
            facesList.innerHTML = '<p>No faces enrolled yet.</p>';
            return;
        }

        // Count occurrences
        const nameCounts = {};
        data.names.forEach(name => {
            nameCounts[name] = (nameCounts[name] || 0) + 1;
        });

        let html = '';
        Object.entries(nameCounts).forEach(([name, count]) => {
            html += `
                <div class="face-item">
                    <div>
                        <div class="face-item-name">${name}</div>
                        <div class="face-item-count">${count} encoding(s)</div>
                    </div>
                    <button class="btn btn-danger" onclick="deleteFace('${name}')">Delete</button>
                </div>
            `;
        });

        facesList.innerHTML = html;
    } catch (error) {
        facesList.innerHTML = '<p>Error loading faces: ' + error.message + '</p>';
    }
}

// Delete face
async function deleteFace(name) {
    if (!confirm(`Are you sure you want to delete all encodings for "${name}"?`)) {
        return;
    }

    try {
        const response = await fetch(`/delete_face/${encodeURIComponent(name)}`, {
            method: 'DELETE'
        });

        const data = await response.json();

        if (data.success) {
            alert(data.message);
            loadFaces();
        } else {
            alert('Error: ' + data.message);
        }
    } catch (error) {
        alert('Error: ' + error.message);
    }
}
