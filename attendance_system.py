import cv2
import numpy as np
import pickle
import pandas as pd
from datetime import datetime
import os

# Load face cascade classifier (OpenCV)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load registered faces from pickle
known_faces = []
if os.path.exists("faces.pkl"):
    with open("faces.pkl", "rb") as f:
        try:
            while True:
                known_faces.append(pickle.load(f))
        except EOFError:
            pass

def histogram_similarity(face1, face2):
    """Calculate histogram similarity between two face images"""
    if face1 is None or face2 is None or face1.size == 0 or face2.size == 0:
        return 0.0
    
    try:
        # Convert to grayscale if needed
        if len(face1.shape) == 3:
            face1_gray = cv2.cvtColor(face1, cv2.COLOR_BGR2GRAY)
        else:
            face1_gray = face1
            
        if len(face2.shape) == 3:
            face2_gray = cv2.cvtColor(face2, cv2.COLOR_BGR2GRAY)
        else:
            face2_gray = face2
        
        # Resize both images to same size for comparison
        face1_resized = cv2.resize(face1_gray, (100, 100))
        face2_resized = cv2.resize(face2_gray, (100, 100))
        
        # Calculate histogram
        hist1 = cv2.calcHist([face1_resized], [0], None, [256], [0, 256])
        hist2 = cv2.calcHist([face2_resized], [0], None, [256], [0, 256])
        
        # Normalize histograms
        hist1 = cv2.normalize(hist1, hist1).flatten()
        hist2 = cv2.normalize(hist2, hist2).flatten()
        
        # Calculate similarity using correlation
        similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        return float(similarity)
    except Exception as e:
        print(f"Error calculating histogram similarity: {e}")
        return 0.0

while True:

    input("\nPress ENTER to capture next student (Ctrl+C to stop)...")

    cap = cv2.VideoCapture(0)
    print("Camera ON - Detecting student...")

    attendance_marked = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        try:
            # Detect faces using Haar Cascade
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                cv2.imshow("Attendance System", frame)
                if cv2.waitKey(1) == 27:
                    break
                continue
            
            # Get first (largest) face detected
            (x, y, w, h) = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            
            # Find best match among known faces
            best_match_name = "Unknown"
            best_similarity = 0.0
            
            for student_data in known_faces:
                student_name = student_data.get("name")
                face_images = student_data.get("face_images", [])
                
                # Compare with each stored face image (take average similarity)
                if face_images:
                    similarities = []
                    for stored_face_image in face_images:
                        sim = histogram_similarity(face_roi, stored_face_image)
                        similarities.append(sim)
                    
                    avg_similarity = np.mean(similarities)
                    
                    # Match if similarity is above threshold (0.6)
                    if avg_similarity > 0.6 and avg_similarity > best_similarity:
                        best_similarity = avg_similarity
                        best_match_name = student_name
            
            # Mark attendance if match found
            if best_match_name != "Unknown":
                now = datetime.now()
                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%H:%M:%S")

                # Prevent duplicate per day
                if os.path.exists("attendance.csv"):
                    df_existing = pd.read_csv("attendance.csv")
                    if ((df_existing["Name"] == best_match_name) &
                        (df_existing["Date"] == date)).any():
                        print(f"{best_match_name} already marked today.")
                    else:
                        df = pd.DataFrame([[best_match_name, date, time]],
                                          columns=["Name", "Date", "Time"])
                        df.to_csv("attendance.csv",
                                  mode='a',
                                  header=not os.path.exists("attendance.csv"),
                                  index=False)
                        print(f"✅ Attendance marked for {best_match_name}")
                else:
                    df = pd.DataFrame([[best_match_name, date, time]],
                                      columns=["Name", "Date", "Time"])
                    df.to_csv("attendance.csv", index=False)
                    print(f"✅ Attendance marked for {best_match_name}")

                # Save face crop
                if not os.path.exists("attendance_images"):
                    os.makedirs("attendance_images")

                timestamp = now.strftime("%Y%m%d_%H%M%S")
                filename = f"{best_match_name}_{timestamp}.jpg"
                filepath = os.path.join("attendance_images", filename)

                cv2.imwrite(filepath, face_roi)

                attendance_marked = True
                break
            
        except Exception as e:
            print(f"Error in attendance detection: {e}")

        # Display frame with face detection box
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "Face Detected", (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        cv2.imshow("Attendance System", frame)

        if attendance_marked:
            break

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Camera OFF")


