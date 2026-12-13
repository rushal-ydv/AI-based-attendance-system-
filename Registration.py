import cv2
import numpy as np
from deepface import DeepFace
import pickle
import os

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    name = input("\nEnter student name (or type exit to stop): ")

    if name.lower() == "exit":
        break

    print(f"Look at camera... Capturing 5 samples for {name}")

    samples_needed = 5
    captured = 0
    embeddings_list = []

    while captured < samples_needed:
        ret, frame = cap.read()
        if not ret:
            continue
        
        try:
            # Extract faces using DeepFace
            detected_faces = DeepFace.extract_faces(frame, enforce_detection=False)
            
            if len(detected_faces) > 0:
                # Get the first detected face
                face_data = detected_faces[0]
                face_region = face_data.get("face")
                
                if face_region is not None:
                    # Get embedding for the face
                    embedding_result = DeepFace.represent(face_region, enforce_detection=False)
                    if embedding_result:
                        embedding = embedding_result[0]["embedding"]
                        embeddings_list.append(embedding)
                        captured += 1
                        print(f"Captured sample {captured}")
        except Exception as e:
            print(f"Error processing frame: {e}")
            continue

        cv2.putText(frame, f"{name} - {captured}/{samples_needed}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Register Face", frame)

        if cv2.waitKey(500) == 27:
            break

    # Save data
    data = {"name": name, "embeddings": embeddings_list}

    faces_data = []

    if os.path.exists("faces.pkl"):
        with open("faces.pkl", "rb") as f:
            try:
                while True:
                    faces_data.append(pickle.load(f))
            except EOFError:
                pass

    # Remove old same-name entry
    faces_data = [d for d in faces_data if d["name"] != name]

    faces_data.append(data)

    with open("faces.pkl", "wb") as f:
        for d in faces_data:
            pickle.dump(d, f)

    print(f"{name} Registered Successfully!\n")

cap.release()
cv2.destroyAllWindows()
print("Registration Stopped.")
