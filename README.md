# Facial Recognition App

A simple web-based facial recognition system built with Python, Flask, and DeepFace library with TensorFlow backend.

## Features

- **Enroll Faces**: Add new people to the system by uploading their photos
- **Recognize Faces**: Upload photos to identify people
- **Live Recognition**: Real-time face recognition using your webcam
- **Manage Faces**: View and delete enrolled faces

## Setup Instructions

### 1. Install Python
Make sure you have Python 3.11+ installed on your PC. (Python 3.13 is supported!)

### 2. Install Dependencies
Open Command Prompt in this directory and run:
```bash
pip install -r requirements.txt
```

**Note**: Installation may take several minutes as it downloads TensorFlow (~330MB) and other AI models.

### 3. Run the Application
```bash
python app.py
```

### 4. Access the Web Interface
Open your browser and go to:
```
http://localhost:5000
```

## How to Use

### Enrolling a Face
1. Click on the "Enroll Face" tab
2. Enter the person's name
3. Upload a clear photo of their face (single face only)
4. Click "Enroll Face"

### Recognizing a Face
1. Click on the "Recognize Face" tab
2. Upload a photo containing one or more faces
3. Click "Recognize Face"
4. The system will identify known faces and show confidence scores

### Live Recognition
1. Click on the "Live Recognition" tab
2. Click "Start Camera"
3. The system will detect and recognize faces in real-time
4. Click "Stop Camera" when done

### Managing Faces
1. Click on the "Manage Faces" tab
2. Click "Refresh List" to see all enrolled faces
3. Click "Delete" next to a name to remove all their encodings

## Tips for Best Results

- Use clear, well-lit photos
- Ensure faces are front-facing
- Avoid sunglasses or face coverings
- Higher resolution photos work better
- Enroll multiple photos of the same person for better accuracy

## Troubleshooting

**Camera not working**: Make sure no other application is using your camera.

**Installation fails**: Ensure Visual C++ Build Tools are installed properly.

**Face not detected**: Try using a clearer photo with better lighting.

**Low recognition accuracy**: Enroll multiple photos of the same person from different angles.

## Technology Stack

- **Backend**: Flask (Python web framework)
- **Face Recognition**: DeepFace library with Facenet model
- **Deep Learning**: TensorFlow 2.20 / Keras
- **Image Processing**: OpenCV
- **Frontend**: HTML, CSS, JavaScript

## File Structure

```
facial-recognition/
├── app.py                 # Flask application
├── requirements.txt       # Python dependencies
├── face_encodings.pkl     # Stored face encodings (auto-generated)
├── known_faces/           # Enrolled face images (auto-generated)
├── templates/
│   └── index.html        # Web interface
└── static/
    ├── style.css         # Styling
    └── script.js         # Frontend logic
```
