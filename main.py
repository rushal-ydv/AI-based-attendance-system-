from fastapi import FastAPI, Request, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi import WebSocket
import subprocess
import cv2
import numpy as np
import base64
import threading
import time
import pickle
import os
import pandas as pd
from datetime import datetime
from PIL import Image
import io
import asyncio

# Import our system camera module
from system_camera import system_cam

app = FastAPI()

# Add CORS middleware for web requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

def cosine_similarity(a, b):
    """Calculate cosine similarity between two vectors"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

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

def load_known_faces():
    """Load registered faces from pickle file"""
    known_faces = []
    if os.path.exists("faces.pkl"):
        with open("faces.pkl", "rb") as f:
            try:
                while True:
                    known_faces.append(pickle.load(f))
            except EOFError:
                pass
    return known_faces

def save_face_data(name, embeddings):
    """Save face data to pickle file"""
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

def mark_attendance(name):
    """Mark attendance for a student"""
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    
    # Prevent duplicate per day
    if os.path.exists("attendance.csv"):
        df_existing = pd.read_csv("attendance.csv")
        if ((df_existing["Name"] == name) & (df_existing["Date"] == date)).any():
            return False, f"{name} already marked today."
    
    # Save attendance
    df = pd.DataFrame([[name, date, time_str]], columns=["Name", "Date", "Time"])
    df.to_csv("attendance.csv", mode='a', header=not os.path.exists("attendance.csv"), index=False)
    
    # Save face image
    if not os.path.exists("attendance_images"):
        os.makedirs("attendance_images")
    
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    filename = f"{name}_{timestamp}.jpg"
    filepath = os.path.join("attendance_images", filename)
    
    # This would normally save the actual face image
    # For now, we'll just create a placeholder
    with open(filepath, 'w') as f:
        f.write("Face image placeholder")
    
    return True, f"Attendance marked for {name}"


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/register-page", response_class=HTMLResponse)
def register_page(request: Request):
    return templates.TemplateResponse("register.html", {"request": request})


@app.get("/register-simple", response_class=HTMLResponse)
def register_simple_page(request: Request):
    return templates.TemplateResponse("register_simple.html", {"request": request})


@app.get("/register-standalone", response_class=HTMLResponse)
def register_standalone_page(request: Request):
    return templates.TemplateResponse("register_standalone.html", {"request": request})


@app.get("/register-system", response_class=HTMLResponse)
def register_system_page(request: Request):
    return templates.TemplateResponse("register_system.html", {"request": request})


@app.get("/register")
def register_student():
    subprocess.Popen(["python", "Registration.py"])
    return {"message": "Registration Started"}


@app.get("/attendance")
def attendance():
    subprocess.Popen(["python", "attendance_system.py"])
    return {"message": "Attendance Started"}


@app.get("/download")
def download():
    return FileResponse("attendance.csv", filename="attendance.csv")


@app.get("/download-registration")
def download_registration():
    """Download student registration CSV file"""
    if os.path.exists("students_registration.csv"):
        return FileResponse("students_registration.csv", filename="students_registration.csv")
    else:
        return {"success": False, "message": "No registration data available"}


@app.post("/api/start-registration")
async def start_registration(request: Request):
    """Start system camera registration"""
    try:
        data = await request.json()
        name = data.get('name', '').strip()
        
        if not name:
            return {"success": False, "message": "Name is required"}
        
        # Initialize registration state
        system_cam.current_name = name
        system_cam.samples_captured = 0
        system_cam.face_images = []
        system_cam.registration_active = True
        
        return {"success": True, "message": "Registration started", "name": name}
        
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.get("/api/registration-status")
async def registration_status():
    """Get current registration status"""
    return {
        "registration_active": system_cam.registration_active,
        "captured_samples": system_cam.samples_captured,
        "samples_needed": system_cam.samples_needed,
        "current_name": system_cam.current_name,
        "face_detected": system_cam.face_detected,
        "success": True
    }


@app.get("/api/camera-frame")
async def get_camera_frame():
    """Get current camera frame for live preview"""
    try:
        frame_base64 = system_cam.get_current_frame_base64()
        if frame_base64:
            return {"frame": frame_base64, "success": True}
        else:
            return {"frame": None, "success": False, "message": "No frame available"}
    except Exception as e:
        return {"frame": None, "success": False, "message": str(e)}


@app.post("/api/stop-registration")
async def stop_registration():
    """Stop current registration"""
    system_cam.stop_registration()
    return {"message": "Registration stopped"}


@app.get("/api/test-camera")
async def test_camera():
    """Test system camera access"""
    try:
        if system_cam.start_camera():
            system_cam.cleanup()
            return {"success": True, "message": "System camera accessible"}
        else:
            return {"success": False, "message": "System camera not accessible"}
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.get("/students-list", response_class=HTMLResponse)
def students_list_page(request: Request):
    return templates.TemplateResponse("students_list.html", {"request": request})


@app.get("/registrations-list", response_class=HTMLResponse)
def registrations_list_page(request: Request):
    """View all student registrations with download option"""
    return templates.TemplateResponse("registration_list.html", {"request": request})


@app.get("/api/registrations")
async def get_registrations():
    """Get all student registrations from CSV"""
    try:
        registration_csv = "students_registration.csv"
        
        if os.path.exists(registration_csv):
            df = pd.read_csv(registration_csv)
            # Convert DataFrame to list of dicts
            registrations = df.to_dict(orient='records')
            return {"success": True, "registrations": registrations}
        else:
            return {"success": True, "registrations": [], "message": "No registrations yet"}
            
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.get("/api/students")
async def get_students():
    """Get list of all registered students"""
    try:
        import pickle
        import os
        from datetime import datetime
        
        students = []
        
        if os.path.exists("faces.pkl"):
            with open("faces.pkl", "rb") as f:
                try:
                    while True:
                        data = pickle.load(f)
                        # Get registration date from the latest image file
                        registration_date = "Unknown"
                        latest_file = None
                        if os.path.exists("attendance_images"):
                            image_files = [f for f in os.listdir("attendance_images") if f.startswith(data["name"])]
                            if image_files:
                                # Get the latest image file
                                latest_file = max(image_files, key=lambda x: os.path.getctime(os.path.join("attendance_images", x)))
                                # Extract date from filename
                                try:
                                    timestamp_str = latest_file.split('_')[-1].replace('.jpg', '')
                                    timestamp = datetime.strptime(timestamp_str, '%Y%m%d_%H%M%S')
                                    registration_date = timestamp.strftime('%Y-%m-%d %H:%M:%S')
                                except:
                                    registration_date = "Unknown"
                        
                        # Count samples from face_images or encodings for backward compatibility
                        samples_count = len(data.get("face_images", data.get("encodings", [])))
                        
                        students.append({
                            "name": data["name"],
                            "registration_date": registration_date,
                            "samples_count": samples_count,
                            "image_path": f"attendance_images/{latest_file}" if latest_file else None
                        })
                except EOFError:
                    pass
        
        return {"success": True, "students": students}
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.get("/api/today-attendance")
async def get_today_attendance():
    """Get today's attendance count"""
    try:
        import pandas as pd
        from datetime import datetime
        
        today = datetime.now().strftime("%Y-%m-%d")
        
        if os.path.exists("attendance.csv"):
            df = pd.read_csv("attendance.csv")
            today_count = len(df[df["Date"] == today]["Name"].unique())
            return {"success": True, "count": today_count}
        else:
            return {"success": True, "count": 0}
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.post("/api/delete-student")
async def delete_student(request: Request):
    """Delete a student from the system"""
    try:
        import pickle
        import os
        
        data = await request.json()
        name = data.get('name', '').strip()
        
        if not name:
            return {"success": False, "message": "Name is required"}
        
        # Load existing data
        faces_data = []
        student_found = False
        
        if os.path.exists("faces.pkl"):
            with open("faces.pkl", "rb") as f:
                try:
                    while True:
                        data = pickle.load(f)
                        if data["name"] != name:
                            faces_data.append(data)
                        else:
                            student_found = True
                except EOFError:
                    pass
        
        if not student_found:
            return {"success": False, "message": "Student not found"}
        
        # Save updated data
        with open("faces.pkl", "wb") as f:
            for d in faces_data:
                pickle.dump(d, f)
        
        # Remove student images
        if os.path.exists("attendance_images"):
            image_files = [f for f in os.listdir("attendance_images") if f.startswith(name)]
            for file in image_files:
                try:
                    os.remove(os.path.join("attendance_images", file))
                except:
                    pass
        
        return {"success": True, "message": f"Student {name} removed successfully"}
        
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.post("/api/capture-sample")
async def capture_sample(request: Request):
    """Capture a face sample for registration from browser frame"""
    try:
        data = await request.json()
        frame_data = data.get('frame')  # base64 encoded image
        name = data.get('name')
        
        if not frame_data:
            return {"success": False, "message": "No frame provided"}
        
        # Decode base64 frame
        frame_bytes = base64.b64decode(frame_data.split(',')[1])
        nparr = np.frombuffer(frame_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return {"success": False, "message": "Failed to decode frame"}
        
        try:
            # Initialize Haar Cascade detector
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                return {"success": False, "message": "No face detected in frame"}
            
            if len(faces) > 1:
                return {"success": False, "message": "Multiple faces detected. Please show only one face."}
            
            # Extract the face region
            (x, y, w, h) = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            
            if face_roi.size == 0:
                return {"success": False, "message": "Failed to extract face region"}
            
            # Store face image in system_cam
            system_cam.face_images.append(face_roi)
            system_cam.samples_captured += 1
            
            return {
                "success": True, 
                "message": f"Sample {system_cam.samples_captured}/5 captured",
                "samples_captured": system_cam.samples_captured
            }
        except Exception as e:
            print(f"Face detection error: {e}")
            return {"success": False, "message": f"Face detection error: {str(e)}"}
    
    except Exception as e:
        return {"success": False, "message": f"Error: {str(e)}"}


@app.post("/api/complete-registration")
async def complete_registration(request: Request):
    """Complete registration and save data to both pickle and CSV"""
    try:
        # Check if we have enough samples
        if system_cam.samples_captured < 5:
            return {"success": False, "message": f"Need {5 - system_cam.samples_captured} more samples"}
        
        if not system_cam.current_name:
            return {"success": False, "message": "No registration in progress"}
        
        # Save registration data to pickle file
        data = {
            "name": system_cam.current_name,
            "face_images": system_cam.face_images,  # List of numpy arrays (face images)
            "timestamp": datetime.now().isoformat()
        }
        
        # Load existing pickle data
        faces_data = []
        if os.path.exists("faces.pkl"):
            with open("faces.pkl", "rb") as f:
                try:
                    while True:
                        faces_data.append(pickle.load(f))
                except EOFError:
                    pass
        
        # Remove old same-name entry
        faces_data = [d for d in faces_data if d.get("name") != system_cam.current_name]
        faces_data.append(data)
        
        # Save faces data to pickle
        with open("faces.pkl", "wb") as f:
            for d in faces_data:
                pickle.dump(d, f)
        
        # Also save to CSV file (students_registration.csv)
        registration_csv = "students_registration.csv"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Read existing CSV data (for updating)
        df_list = []
        if os.path.exists(registration_csv):
            df_existing = pd.read_csv(registration_csv)
            # Remove old entry with same name
            df_existing = df_existing[df_existing["Name"] != system_cam.current_name]
            df_list.append(df_existing)
        
        # Create new registration entry
        new_entry = pd.DataFrame([{
            "Name": system_cam.current_name,
            "Registration Date": timestamp,
            "Number of Samples": system_cam.samples_captured,
            "Status": "Registered"
        }])
        
        # Combine and save
        if df_list:
            df_final = pd.concat([df_list[0], new_entry], ignore_index=True)
        else:
            df_final = new_entry
        
        df_final.to_csv(registration_csv, index=False)
        print(f"✓ Registered {system_cam.current_name} with {system_cam.samples_captured} samples")
        print(f"✓ Saved to students_registration.csv")
        
        message = f"{system_cam.current_name} registered successfully with {system_cam.samples_captured} face samples!"
        system_cam.stop_registration()
        
        return {"success": True, "message": message}
        
    except Exception as e:
        print(f"Error completing registration: {e}")
        return {"success": False, "message": f"Error: {str(e)}"}


# New integrated endpoints

@app.get("/registration", response_class=HTMLResponse)
def registration_page(request: Request):
    """New registration page"""
    return templates.TemplateResponse("registration.html", {"request": request})


@app.get("/attendance", response_class=HTMLResponse)
def attendance_page(request: Request):
    """New attendance page"""
    return templates.TemplateResponse("attendance.html", {"request": request})


@app.post("/api/register-student")
async def register_student_api(request: Request):
    """Register a new student with face samples using OpenCV"""
    try:
        data = await request.json()
        name = data.get('name', '').strip()
        
        if not name:
            return {"success": False, "message": "Name is required"}
        
        # Start camera capture
        if not system_cam.start_camera():
            return {"success": False, "message": "Cannot access camera"}
        
        # Initialize face cascade
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Capture 5 samples
        face_images = []
        samples_captured = 0
        
        for i in range(5):
            # Wait for face detection and capture
            frame = system_cam.capture_frame()
            if frame is None:
                return {"success": False, "message": f"Failed to capture frame {i+1}"}
            
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                
                if len(faces) == 0:
                    return {"success": False, "message": f"No face detected in sample {i+1}"}
                
                if len(faces) > 1:
                    return {"success": False, "message": f"Multiple faces detected in sample {i+1}. Please show only one face."}
                
                # Extract face region
                (x, y, w, h) = faces[0]
                face_roi = frame[y:y+h, x:x+w]
                
                if face_roi.size == 0:
                    return {"success": False, "message": f"Failed to extract face in sample {i+1}"}
                
                face_images.append(face_roi)
                samples_captured += 1
                
            except Exception as e:
                return {"success": False, "message": f"Error processing sample {i+1}: {str(e)}"}
        
        # Save registration data with face images
        data = {
            "name": name,
            "face_images": face_images,
            "timestamp": datetime.now().isoformat()
        }
        
        faces_data = []
        if os.path.exists("faces.pkl"):
            with open("faces.pkl", "rb") as f:
                try:
                    while True:
                        faces_data.append(pickle.load(f))
                except EOFError:
                    pass
        
        faces_data = [d for d in faces_data if d.get("name") != name]
        faces_data.append(data)
        
        with open("faces.pkl", "wb") as f:
            for d in faces_data:
                pickle.dump(d, f)
        
        # Save face image
        if not os.path.exists("attendance_images"):
            os.makedirs("attendance_images")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{name}_{timestamp}.jpg"
        filepath = os.path.join("attendance_images", filename)
        
        # Save the last captured frame
        cv2.imwrite(filepath, frame)
        
        system_cam.cleanup()
        
        return {"success": True, "message": f"{name} registered successfully with {samples_captured} samples"}
        
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.post("/api/mark-attendance")
async def mark_attendance_api(request: Request):
    """Mark attendance for a recognized student"""
    try:
        data = await request.json()
        name = data.get('name', '').strip()
        
        if not name:
            return {"success": False, "message": "Name is required"}
        
        success, message = mark_attendance(name)
        return {"success": success, "message": message}
        
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.get("/api/today-attendance-log")
async def get_today_attendance_log():
    """Get today's attendance log"""
    try:
        from datetime import datetime
        
        today = datetime.now().strftime("%Y-%m-%d")
        
        if os.path.exists("attendance.csv"):
            df = pd.read_csv("attendance.csv")
            today_df = df[df["Date"] == today]
            
            attendance = []
            for _, row in today_df.iterrows():
                attendance.append({
                    "name": row["Name"],
                    "date": row["Date"],
                    "time": row["Time"]
                })
            
            return {"success": True, "attendance": attendance}
        else:
            return {"success": True, "attendance": []}
            
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.get("/api/total-students")
async def get_total_students():
    """Get total number of registered students"""
    try:
        known_faces = load_known_faces()
        return {"success": True, "count": len(known_faces)}
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.post("/api/recognize-face")
async def recognize_face_api(request: Request):
    """Recognize a face from uploaded image using OpenCV histogram matching"""
    try:
        data = await request.json()
        image_data = data.get('image', '')
        
        if not image_data:
            return {"success": False, "message": "No image data provided"}
        
        # Decode base64 image
        image_bytes = base64.b64decode(image_data.split(',')[1])
        image = Image.open(io.BytesIO(image_bytes))
        frame = np.array(image)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        try:
            # Initialize face cascade
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                return {"success": False, "message": "No face detected"}
            
            # Extract first face region
            (x, y, w, h) = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            
            if face_roi.size == 0:
                return {"success": False, "message": "Failed to extract face"}
            
        except Exception as e:
            return {"success": False, "message": f"Error processing face: {str(e)}"}
        
        # Load known faces
        known_faces = load_known_faces()
        
        # Compare with known faces using histogram similarity
        best_match = None
        best_similarity = 0
        
        for student_data in known_faces:
            student_name = student_data.get("name")
            face_images = student_data.get("face_images", [])
            
            if face_images:
                similarities = []
                for stored_face_image in face_images:
                    sim = histogram_similarity(face_roi, stored_face_image)
                    similarities.append(sim)
                
                avg_similarity = np.mean(similarities) if similarities else 0.0
                
                if avg_similarity > best_similarity and avg_similarity > 0.6:
                    best_similarity = avg_similarity
                    best_match = student_name
        
        if best_match:
            return {"success": True, "name": best_match, "similarity": float(best_similarity)}
        else:
            return {"success": False, "message": "Unknown face"}
            
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.post("/api/continuous-attendance")
async def continuous_attendance_api(request: Request):
    """Continuous attendance taking with real-time face recognition"""
    try:
        # This endpoint will be called by the frontend every 2 seconds
        # when the attendance session is active
        
        # For now, return a placeholder response
        # In a real implementation, this would capture from the camera
        # and perform real-time recognition
        
        return {"success": True, "message": "Continuous attendance monitoring active"}
        
    except Exception as e:
        return {"success": False, "message": str(e)}


# WebSocket for real-time camera streaming
@app.websocket("/ws/camera")
async def websocket_camera(websocket: WebSocket):
    """WebSocket endpoint for real-time camera streaming with OpenCV face detection"""
    await websocket.accept()
    
    # Start camera
    if not system_cam.start_camera():
        await websocket.send_json({"success": False, "message": "Cannot access camera"})
        return
    
    # Initialize face cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    try:
        while True:
            # Capture frame
            frame = system_cam.capture_frame()
            if frame is None:
                await websocket.send_json({"success": False, "message": "Failed to capture frame"})
                continue
            
            try:
                # Detect faces using Haar Cascade
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                
                # Draw bounding boxes
                if len(faces) > 0:
                    for (x, y, w, h) in faces:
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                        cv2.putText(frame, "Face Detected", (x, y-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            except Exception as e:
                print(f"Face detection error in WebSocket: {e}")
            
            # Convert to base64
            _, buffer = cv2.imencode('.jpg', frame)
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Send frame to client
            await websocket.send_json({
                "success": True,
                "frame": frame_base64,
                "face_detected": len(faces) > 0,
                "faces_count": len(faces)
            })
            
            # Small delay to control frame rate
            await asyncio.sleep(0.1)
            
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        system_cam.cleanup()


# Server startup
if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting AI Attendance System...")
    print("📍 Server running at: http://localhost:8000")
    print("📋 Dashboard: http://localhost:8000")
    print("📝 Registration: http://localhost:8000/registration")
    print("📊 Attendance: http://localhost:8000/attendance")
    print("👥 Students: http://localhost:8000/students-list")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 50)
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
