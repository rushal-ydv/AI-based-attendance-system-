import cv2
import numpy as np
from deepface import DeepFace
import pickle
import os
import threading
import time
from datetime import datetime

class WebRegistration:
    def __init__(self):
        self.cap = None
        self.is_capturing = False
        self.samples_needed = 5
        self.captured_samples = []
        self.current_name = ""
        self.registration_complete = False
        self.error_message = ""
        self.current_frame = None
        
    def start_camera(self):
        """Start camera capture"""
        try:
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.error_message = "Cannot access camera"
                return False
            return True
        except Exception as e:
            self.error_message = f"Camera error: {str(e)}"
            return False
    
    def capture_samples(self, name):
        """Capture face samples for registration"""
        if not self.start_camera():
            return False
            
        self.current_name = name
        self.captured_samples = []
        self.is_capturing = True
        self.registration_complete = False
        self.error_message = ""
        
        captured = 0
        
        while captured < self.samples_needed and self.is_capturing:
            ret, frame = self.cap.read()
            if not ret:
                self.error_message = "Failed to capture frame"
                break
            
            try:
                detected_faces = DeepFace.extract_faces(frame, enforce_detection=False)
                
                if len(detected_faces) > 0:
                    # Get embedding for first detected face
                    face_data = detected_faces[0]
                    face_region = face_data.get("face")
                    
                    if face_region is not None:
                        embedding_result = DeepFace.represent(face_region, enforce_detection=False)
                        if embedding_result:
                            embedding = embedding_result[0]["embedding"]
                            self.captured_samples.append(embedding)
                            captured += 1
                            
                            # Add visual feedback to frame
                            cv2.putText(frame, f"Captured: {captured}/{self.samples_needed}", 
                                       (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                            # Draw face bounding box
                            region = face_data.get("facial_area", {})
                            x1 = region.get("x", 0)
                            y1 = region.get("y", 0)
                            x2 = x1 + region.get("w", 100)
                            y2 = y1 + region.get("h", 100)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        else:
                            cv2.putText(frame, "Face detected but embedding failed", 
                                       (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    else:
                        cv2.putText(frame, "No face detected", 
                                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    cv2.putText(frame, "No face detected", 
                               (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            except Exception as e:
                print(f"Error during face detection: {e}")
                cv2.putText(frame, f"Error: {str(e)[:30]}", 
                           (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Save frame for web display
            self.current_frame = frame.copy()
            
            # Small delay between captures
            time.sleep(0.5)
        
        self.is_capturing = False
        
        if captured == self.samples_needed:
            # Save to database
            self.save_registration(name, self.captured_samples)
            self.registration_complete = True
            return True
        else:
            self.error_message = "Registration failed"
            return False
    
    def save_registration(self, name, embeddings):
        """Save registration data"""
        data = {"name": name, "embeddings": embeddings}
        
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
    
    def get_current_frame(self):
        """Get current frame for web display"""
        if hasattr(self, 'current_frame'):
            return self.current_frame
        return None
    
    def stop_capture(self):
        """Stop camera capture"""
        self.is_capturing = False
        if self.cap:
            self.cap.release()
            self.cap = None
    
    def cleanup(self):
        """Cleanup resources"""
        self.stop_capture()

# Global registration instance
web_reg = WebRegistration()

if __name__ == "__main__":
    # Test registration
    name = input("Enter student name: ")
    if web_reg.capture_samples(name):
        print(f"{name} registered successfully!")
    else:
        print(f"Registration failed: {web_reg.error_message}")
    web_reg.cleanup()