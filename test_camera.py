import cv2
import sys

print("Testing camera access...")
print(f"OpenCV version: {cv2.__version__}")

# Try to open cameras
for i in range(3):
    print(f"\nTrying camera index {i}...")

    # Try with DirectShow (Windows)
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)

    if cap.isOpened():
        print(f"  ✓ Camera {i} opened successfully with DirectShow")
        ret, frame = cap.read()
        if ret:
            print(f"  ✓ Can read frames: {frame.shape}")
        else:
            print(f"  ✗ Cannot read frames")
        cap.release()
    else:
        print(f"  ✗ Camera {i} failed to open with DirectShow")

        # Try without DirectShow
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"  ✓ Camera {i} opened successfully (default backend)")
            ret, frame = cap.read()
            if ret:
                print(f"  ✓ Can read frames: {frame.shape}")
            else:
                print(f"  ✗ Cannot read frames")
            cap.release()
        else:
            print(f"  ✗ Camera {i} failed to open")

print("\n" + "="*50)
print("Camera test complete!")
print("If no cameras were detected, check:")
print("1. Camera is connected and powered on")
print("2. No other app is using the camera")
print("3. Windows camera privacy settings allow app access")
