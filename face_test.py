import sys
import cv2
from insightface.app import FaceAnalysis

# Load insightface model
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(320,320))

# Start camera
cap = cv2.VideoCapture(0)

ret, frame = cap.read()

if ret:
    faces = app.get(frame)
    print("Face detection working correctly, found", len(faces), "faces")
else:
    print("Camera capture failed")

cap.release()