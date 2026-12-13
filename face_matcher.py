"""
Face Matching Utility using face_recognition library
Used for comparing captured faces against registered student faces
"""

import face_recognition
import numpy as np
import pickle
import os
import cv2


class FaceMatcher:
    """
    Matches incoming faces against registered student face encodings
    """
    
    def __init__(self, tolerance=0.6):
        """
        Initialize face matcher
        
        Args:
            tolerance: How much distance is allowed (0.6 is default, 0.5 is stricter)
        """
        self.tolerance = tolerance
        self.known_encodings = {}  # {name: [encodings]}
        self.load_known_faces()
    
    def load_known_faces(self):
        """Load all registered student face encodings from pickle file"""
        if not os.path.exists("faces.pkl"):
            print("No registered faces found")
            return False
        
        try:
            with open("faces.pkl", "rb") as f:
                while True:
                    try:
                        data = pickle.load(f)
                        name = data.get("name")
                        encodings = data.get("encodings", [])
                        
                        if name and encodings:
                            self.known_encodings[name] = encodings
                            print(f"Loaded {len(encodings)} encodings for {name}")
                    except EOFError:
                        break
            
            return len(self.known_encodings) > 0
        except Exception as e:
            print(f"Error loading known faces: {e}")
            return False
    
    def find_match(self, frame):
        """
        Find matching student for face in frame
        
        Args:
            frame: OpenCV frame (BGR format)
        
        Returns:
            {
                "match_found": bool,
                "name": str,
                "confidence": float (0-1, higher is better),
                "face_locations": list
            }
        """
        if not self.known_encodings:
            return {
                "match_found": False,
                "name": "Unknown",
                "confidence": 0,
                "message": "No registered faces"
            }
        
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Resize for faster processing
            small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.25, fy=0.25)
            
            # Detect faces in frame
            face_locations = face_recognition.face_locations(small_frame, model="hog")
            
            if len(face_locations) == 0:
                return {
                    "match_found": False,
                    "name": "Unknown",
                    "confidence": 0,
                    "message": "No face detected"
                }
            
            # Generate encodings for detected faces
            face_encodings = face_recognition.face_encodings(small_frame, face_locations)
            
            if len(face_encodings) == 0:
                return {
                    "match_found": False,
                    "name": "Unknown",
                    "confidence": 0,
                    "message": "Failed to generate face encoding"
                }
            
            # Compare with known faces
            unknown_encoding = face_encodings[0]
            best_match_name = "Unknown"
            best_match_distance = float('inf')
            
            for name, known_encodings_list in self.known_encodings.items():
                # Compare with all stored encodings for this person
                distances = face_recognition.face_distance(known_encodings_list, unknown_encoding)
                
                # Get minimum distance
                min_distance = np.min(distances)
                
                # Update best match
                if min_distance < best_match_distance:
                    best_match_distance = min_distance
                    best_match_name = name
            
            # Check if match is within tolerance
            match_found = best_match_distance <= self.tolerance
            
            # Confidence score (inverse of distance, normalized)
            confidence = max(0, 1 - (best_match_distance / self.tolerance)) if match_found else 0
            
            return {
                "match_found": match_found,
                "name": best_match_name if match_found else "Unknown",
                "confidence": float(confidence),
                "distance": float(best_match_distance),
                "face_locations": face_locations
            }
        
        except Exception as e:
            print(f"Error in face matching: {e}")
            return {
                "match_found": False,
                "name": "Unknown",
                "confidence": 0,
                "message": f"Error: {str(e)}"
            }
    
    def reload_faces(self):
        """Reload known faces from disk"""
        self.known_encodings = {}
        return self.load_known_faces()


# Global instance
face_matcher = FaceMatcher(tolerance=0.6)
