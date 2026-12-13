import cv2
import numpy as np
import base64
import threading
import time

# Load OpenCV face cascade classifier (no external dependencies!)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

class SystemCamera:
    def __init__(self):
        self.cap = None
        self.is_running = False
        self.current_frame = None
        self.face_detected = False
        self.samples_captured = 0
        self.samples_needed = 5
        self.face_images = []  # Store face images (instead of encodings)
        self.current_name = ""
        self.registration_active = False
        self.face_locations = []  # Store face locations for visualization
        
    def start_camera(self):
        """Start system camera capture"""
        try:
            self.cap = cv2.VideoCapture(0)
            if self.cap.isOpened():
                print("✓ Camera opened successfully")
                self.is_running = True
                return True
            else:
                print("❌ Cannot access camera")
                return False
                
        except Exception as e:
            print(f"Camera error: {str(e)}")
            return False
    
    def capture_frame(self):
        """Capture a single frame from system camera"""
        if self.cap is None or not self.is_running:
            return None
            
        ret, frame = self.cap.read()
        if not ret:
            return None
            
        return frame
    
    def process_frame_for_detection(self, frame):
        """Process frame for face detection using Haar Cascades"""
        if frame is None:
            return None, False
            
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            frame_copy = frame.copy()
            if len(faces) > 0:
                self.face_detected = True
                self.face_locations = faces
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame_copy, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame_copy, "Face Detected", (x, y-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                return frame_copy, True
            else:
                self.face_detected = False
                return frame, False
        
        except Exception as e:
            print(f"Detection error: {e}")
            self.face_detected = False
            return frame, False
    
    def convert_frame_to_base64(self, frame):
        """Convert frame to base64 for web transmission"""
        if frame is None:
            return None
            
        _, buffer = cv2.imencode('.jpg', frame)
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        return frame_base64
    
    def start_continuous_capture(self):
        """Start continuous frame capture for live preview"""
        def capture_loop():
            while self.is_running:
                frame = self.capture_frame()
                if frame is not None:
                    processed_frame, face_detected = self.process_frame_for_detection(frame.copy())
                    self.current_frame = processed_frame
                time.sleep(0.1)  # 10 FPS
        
        if not self.is_running:
            if not self.start_camera():
                return False
        
        thread = threading.Thread(target=capture_loop)
        thread.daemon = True
        thread.start()
        return True
    
    def capture_sample(self):
        """Capture a face sample for registration and store as image"""
        if not self.registration_active:
            return False, "Registration not active"
            
        frame = self.capture_frame()
        if frame is None:
            return False, "Failed to capture frame"
        
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                return False, "No face detected"
            
            if len(faces) > 1:
                return False, "Multiple faces detected. Please show one face only."
            
            # Extract face region
            (x, y, w, h) = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            
            # Store face image
            self.face_images.append(face_roi)
            self.samples_captured += 1
            
            print(f"✓ Captured sample {self.samples_captured}/{self.samples_needed} for {self.current_name}")
            return True, f"Sample {self.samples_captured}/{self.samples_needed} captured"
            
        except Exception as e:
            print(f"Error capturing sample: {e}")
            return False, f"Error: {str(e)}"
    
    def start_registration(self, name):
        """Start registration process"""
        self.current_name = name
        self.samples_captured = 0
        self.face_images = []
        self.registration_active = True
        
        # Start continuous capture for live preview
        self.start_continuous_capture()
        
        return True
    
    def stop_registration(self):
        """Stop registration process"""
        self.registration_active = False
        self.samples_captured = 0
        self.face_images = []
        self.current_name = ""
    
    def save_registration(self):
        """Save registration data to file"""
        if not self.registration_active or self.samples_captured < self.samples_needed:
            return False, "Registration incomplete"
            
        import pickle
        import os
        from datetime import datetime
        
        # Create registration data with face images
        data = {
            "name": self.current_name,
            "face_images": self.face_images,
            "timestamp": datetime.now().isoformat()
        }
        
        # Load existing data
        faces_data = []
        if os.path.exists("faces.pkl"):
            with open("faces.pkl", "rb") as f:
                try:
                    while True:
                        faces_data.append(pickle.load(f))
                except EOFError:
                    pass
        
        # Remove old same-name entry
        faces_data = [d for d in faces_data if d.get("name") != self.current_name]
        faces_data.append(data)
        
        # Save faces data
        with open("faces.pkl", "wb") as f:
            for d in faces_data:
                pickle.dump(d, f)
        
        # Save live pictures
        frame = self.capture_frame()
        if frame is not None:
            try:
                if not os.path.exists("attendance_images"):
                    os.makedirs("attendance_images")
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                
                if len(faces) > 0:
                    (x, y, w, h) = faces[0]
                    face_crop = frame[y:y+h, x:x+w]
                    
                    now = datetime.now()
                    timestamp = now.strftime("%Y%m%d_%H%M%S")
                    filename = f"{self.current_name}_{timestamp}.jpg"
                    filepath = os.path.join("attendance_images", filename)
                    
                    cv2.imwrite(filepath, face_crop)
                    print(f"✓ Saved registration image: {filename}")
            except Exception as e:
                print(f"Error saving face image: {e}")
        
        print(f"✓ Registered {self.current_name} with {self.samples_captured} face samples")
        return True, f"{self.current_name} registered successfully with {self.samples_captured} samples"
    
    def get_current_frame_base64(self):
        """Get current processed frame as base64"""
        if self.current_frame is not None:
            return self.convert_frame_to_base64(self.current_frame)
        return None
    
    def cleanup(self):
        """Cleanup resources"""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None

# Global system camera instance
system_cam = SystemCamera()