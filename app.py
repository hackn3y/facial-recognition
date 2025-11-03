import os
import warnings

# Suppress all warnings before importing TensorFlow/DeepFace
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN custom ops
warnings.filterwarnings('ignore')

import cv2
import numpy as np
import pickle
from flask import Flask, render_template, request, jsonify, Response
from datetime import datetime
import logging

# Set up logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('werkzeug').setLevel(logging.ERROR)

# Import DeepFace after environment setup
from deepface import DeepFace

app = Flask(__name__)

# Configuration
KNOWN_FACES_DIR = "known_faces"
ENCODINGS_FILE = "face_encodings.pkl"
MODEL_NAME = "Facenet"  # Options: VGG-Face, Facenet, OpenFace, DeepFace, DeepID, Dlib, ArcFace

# Ensure directories exist
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# Load or initialize face encodings
def load_encodings():
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, 'rb') as f:
            return pickle.load(f)
    return {"names": [], "encodings": [], "image_paths": []}

def save_encodings(data):
    with open(ENCODINGS_FILE, 'wb') as f:
        pickle.dump(data, f)

# Global variables
known_faces_data = load_encodings()
camera = None
camera_index = 0  # Default camera index

def get_face_encoding(image_path):
    """Extract face encoding from image using DeepFace"""
    # Try multiple detector backends in order of preference
    detectors = ['opencv', 'ssd', 'mtcnn', 'retinaface']

    for detector in detectors:
        try:
            print(f"Trying detector: {detector}")
            # Get face embedding
            embedding_objs = DeepFace.represent(
                img_path=image_path,
                model_name=MODEL_NAME,
                enforce_detection=True,
                detector_backend=detector
            )

            if len(embedding_objs) == 0:
                continue  # Try next detector

            if len(embedding_objs) > 1:
                return None, "Multiple faces detected. Please use an image with only one face."

            print(f"Successfully detected face with {detector}")
            return embedding_objs[0]["embedding"], None

        except Exception as e:
            print(f"Detector {detector} failed: {str(e)}")
            continue

    # If all detectors failed, try with enforce_detection=False
    try:
        print("Trying with enforce_detection=False")
        embedding_objs = DeepFace.represent(
            img_path=image_path,
            model_name=MODEL_NAME,
            enforce_detection=False,
            detector_backend="opencv"
        )

        if len(embedding_objs) > 0:
            print("Face detected with relaxed settings")
            return embedding_objs[0]["embedding"], None
    except Exception as e:
        print(f"Final attempt failed: {str(e)}")

    return None, "No face detected. Please ensure: 1) The image shows a clear face, 2) Face is well-lit, 3) Face is front-facing"

def find_matches(target_encoding, threshold=0.6):
    """Find matching faces using cosine similarity"""
    if len(known_faces_data["encodings"]) == 0:
        return []

    matches = []
    target_array = np.array(target_encoding)

    for idx, known_encoding in enumerate(known_faces_data["encodings"]):
        known_array = np.array(known_encoding)

        # Calculate cosine similarity
        similarity = np.dot(target_array, known_array) / (
            np.linalg.norm(target_array) * np.linalg.norm(known_array)
        )

        # Convert similarity to distance (0 = identical, 1 = completely different)
        distance = 1 - similarity

        if distance < threshold:
            matches.append({
                "name": known_faces_data["names"][idx],
                "distance": distance,
                "confidence": (1 - distance) * 100
            })

    return matches

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/favicon.ico')
def favicon():
    return '', 204  # No content

@app.route('/enroll', methods=['POST'])
def enroll_face():
    """Enroll a new face"""
    try:
        name = request.form.get('name')
        image_file = request.files.get('image')

        if not name or not image_file:
            return jsonify({"success": False, "message": "Name and image required"})

        # Save uploaded image
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        image_path = os.path.join(KNOWN_FACES_DIR, f"{name}_{timestamp}.jpg")
        image_file.save(image_path)

        # Extract face encoding
        encoding, error = get_face_encoding(image_path)

        if error:
            os.remove(image_path)
            return jsonify({"success": False, "message": error})

        # Add to known faces
        known_faces_data["names"].append(name)
        known_faces_data["encodings"].append(encoding)
        known_faces_data["image_paths"].append(image_path)
        save_encodings(known_faces_data)

        return jsonify({"success": True, "message": f"Successfully enrolled {name}"})

    except Exception as e:
        return jsonify({"success": False, "message": str(e)})

@app.route('/recognize', methods=['POST'])
def recognize_face():
    """Recognize a face from uploaded image"""
    try:
        image_file = request.files.get('image')

        if not image_file:
            return jsonify({"success": False, "message": "Image required"})

        # Save temporary image
        temp_path = "temp_recognize.jpg"
        image_file.save(temp_path)

        try:
            # Extract face encodings from uploaded image
            embedding_objs = DeepFace.represent(
                img_path=temp_path,
                model_name=MODEL_NAME,
                enforce_detection=True,
                detector_backend="opencv"
            )

            if len(embedding_objs) == 0:
                os.remove(temp_path)
                return jsonify({"success": False, "message": "No face detected"})

            results = []
            for embedding_obj in embedding_objs:
                matches = find_matches(embedding_obj["embedding"], threshold=0.6)

                if matches:
                    # Get best match
                    best_match = min(matches, key=lambda x: x["distance"])
                    results.append({
                        "name": best_match["name"],
                        "confidence": f"{best_match['confidence']:.2f}%"
                    })
                else:
                    results.append({"name": "Unknown", "confidence": "N/A"})

            os.remove(temp_path)
            return jsonify({"success": True, "faces": results})

        except Exception as e:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise e

    except Exception as e:
        return jsonify({"success": False, "message": str(e)})

@app.route('/list_faces')
def list_faces():
    """List all enrolled faces"""
    unique_names = list(set(known_faces_data["names"]))
    return jsonify({"names": unique_names, "total": len(known_faces_data["names"])})

@app.route('/delete_face/<name>', methods=['DELETE'])
def delete_face(name):
    """Delete all encodings for a specific name"""
    try:
        indices_to_remove = [i for i, n in enumerate(known_faces_data["names"]) if n == name]

        if not indices_to_remove:
            return jsonify({"success": False, "message": "Name not found"})

        # Remove from lists (in reverse to maintain indices)
        for index in sorted(indices_to_remove, reverse=True):
            # Delete image file
            if index < len(known_faces_data["image_paths"]):
                img_path = known_faces_data["image_paths"][index]
                if os.path.exists(img_path):
                    os.remove(img_path)
                del known_faces_data["image_paths"][index]

            del known_faces_data["names"][index]
            del known_faces_data["encodings"][index]

        save_encodings(known_faces_data)

        return jsonify({"success": True, "message": f"Deleted {len(indices_to_remove)} encoding(s) for {name}"})

    except Exception as e:
        return jsonify({"success": False, "message": str(e)})

def generate_frames():
    """Generate video frames for live recognition"""
    global camera, camera_index

    print(f"Trying to open camera {camera_index}...")
    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # Use DirectShow on Windows

    if not camera.isOpened():
        print("Error: Could not open any camera")
        # Send error frame
        error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(error_frame, "Camera Error: No camera found", (50, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        ret, buffer = cv2.imencode('.jpg', error_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        return

    # Set camera properties for better performance
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 30)

    # Face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Cache for face recognition (to avoid processing every frame)
    frame_count = 0
    recognition_cache = {}  # {face_id: (name, confidence)}
    RECOGNITION_INTERVAL = 15  # Process recognition every 15 frames (about 0.5 seconds)

    while True:
        success, frame = camera.read()
        if not success:
            break

        frame_count += 1

        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Use more aggressive detection for better results
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50))

        # Show detection count on frame
        cv2.putText(frame, f"Faces detected: {len(faces)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Enrolled: {len(set(known_faces_data['names']))}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Process each detected face
        for idx, (x, y, w, h) in enumerate(faces):
            face_id = f"face_{idx}"

            # Only run recognition every N frames to improve performance
            if frame_count % RECOGNITION_INTERVAL == 0 and len(known_faces_data['encodings']) > 0:
                # Add padding to face region for better detection
                padding = int(w * 0.2)
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(frame.shape[1], x + w + padding)
                y2 = min(frame.shape[0], y + h + padding)

                face_img = frame[y1:y2, x1:x2]
                temp_face_path = f"temp_face_{idx}.jpg"

                # Save with higher quality
                cv2.imwrite(temp_face_path, face_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

                try:
                    # Try faster detection for live camera
                    embedding_objs = DeepFace.represent(
                        img_path=temp_face_path,
                        model_name=MODEL_NAME,
                        enforce_detection=False,  # More lenient for live feed
                        detector_backend="opencv"
                    )

                    if len(embedding_objs) > 0:
                        encoding = embedding_objs[0]["embedding"]
                        matches = find_matches(encoding, threshold=0.7)  # More lenient for live video

                        if matches:
                            best_match = min(matches, key=lambda x: x["distance"])
                            recognition_cache[face_id] = (best_match["name"], best_match["confidence"])
                            print(f"✓ Recognized: {best_match['name']} - Confidence: {best_match['confidence']:.1f}% (Distance: {best_match['distance']:.3f})")
                        else:
                            # Show closest match even if below threshold for debugging
                            if len(known_faces_data["encodings"]) > 0:
                                all_matches = find_matches(encoding, threshold=1.0)  # Get all matches
                                if all_matches:
                                    closest = min(all_matches, key=lambda x: x["distance"])
                                    print(f"✗ Unknown - Closest: {closest['name']} ({closest['confidence']:.1f}%, Distance: {closest['distance']:.3f}) - THRESHOLD NOT MET")
                            recognition_cache[face_id] = ("Unknown", 0)
                    else:
                        recognition_cache[face_id] = ("Unknown", 0)

                    if os.path.exists(temp_face_path):
                        os.remove(temp_face_path)

                except Exception as e:
                    print(f"Recognition error: {e}")
                    recognition_cache[face_id] = ("Unknown", 0)

            # Get cached recognition result or use "Detecting..."
            if len(known_faces_data['encodings']) == 0:
                name = "No faces enrolled"
                confidence = 0
                color = (255, 255, 0)  # Yellow for no enrollment
            elif face_id in recognition_cache:
                name, confidence = recognition_cache[face_id]
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            else:
                name = "Detecting..."
                confidence = 0
                color = (255, 165, 0)  # Orange for detecting

            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(frame, (x, y+h-35), (x+w, y+h), color, cv2.FILLED)

            label = f"{name}"
            if confidence > 0:
                label += f" ({confidence:.1f}%)"

            cv2.putText(frame, label, (x + 6, y+h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    """Stop the camera"""
    global camera
    if camera is not None:
        camera.release()
        camera = None
    return jsonify({"success": True})

@app.route('/set_camera/<int:index>', methods=['POST'])
def set_camera(index):
    """Set the camera index to use"""
    global camera_index, camera

    # Stop current camera if running
    if camera is not None:
        camera.release()
        camera = None

    camera_index = index
    print(f"Camera index set to {camera_index}")
    return jsonify({"success": True, "camera_index": camera_index})

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Facial Recognition App Started!")
    print("="*60)
    print(f"📷 Model: {MODEL_NAME}")
    print(f"👤 Enrolled faces: {len(set(known_faces_data['names']))}")
    print(f"🌐 Open your browser: http://localhost:5000")
    print("="*60)
    print("Press Ctrl+C to stop the server\n")

    # Run with cleaner output
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
