# AI Attendance System - Integrated Web Application

This is a complete AI-powered attendance system that runs entirely through `main.py` as a FastAPI web application. The system uses face recognition to register students and mark attendance automatically.

## Features

- **Web-based Interface**: Complete web interface for registration and attendance
- **Face Recognition**: Uses InsightFace for accurate face detection and recognition
- **Real-time Processing**: Live camera streaming and face detection
- **Attendance Tracking**: Automatic attendance logging with CSV export
- **Student Management**: Add, view, and delete student records
- **No Subprocess Dependencies**: Everything runs through the main FastAPI application

## Project Structure

```
108 ADVANCE level/
├── main.py                    # Main FastAPI application (START HERE)
├── system_camera.py          # Camera management and face capture
├── templates/                # HTML templates
│   ├── index.html           # Main dashboard
│   ├── registration.html    # Student registration interface
│   ├── attendance.html      # Attendance taking interface
│   └── students_list.html   # Student management interface
├── static/                  # Static files (CSS, JS)
├── attendance_images/       # Saved face images
├── faces.pkl               # Registered face data
├── attendance.csv          # Attendance records
└── test_integration.py     # Integration test script
```
### Team MAMBERS 
1.**RUSHAL KUMAR YADAV**:
AI-powered attendance system using Face Recognition and Fast API for automated attendance tracking.

2.**RAKESH YADAV**:
Frontend: Developed the user interface and integrated it with Fast API backend APIs for seamless communication.

3.**AKANKSHA TIWARI**:
Computer Vision: Implemented real-time face detection using YOLO and OpenCV for automated attendance tracking.

4.**PRICE**:
Backend Development: Developed REST APIs using Fast API and managed database operations and application logic.


## Installation

1. **Install required packages**:
```bash
pip install fastapi uvicorn opencv-python numpy insightface pandas pillow
```

2. **Download the model** (InsightFace will download automatically on first run)

## Quick Start

1. **Start the server**:
```bash
python main.py
```

2. **Open your browser** and visit:
   - Main Dashboard: `http://localhost:8000`
   - Registration: `http://localhost:8000/registration`
   - Attendance: `http://localhost:8000/attendance`
   - Students List: `http://localhost:8000/students-list`

3. **Test the integration**:
```bash
python test_integration.py
```

## Usage

### Registration
1. Go to the Registration page
2. Enter student name
3. Position face in camera frame
4. Capture 5 face samples
5. Student is automatically saved with face data

### Attendance Taking
1. Go to the Attendance page
2. Start the session
3. Students look at the camera
4. System automatically recognizes and marks attendance
5. View real-time attendance log

### Student Management
1. View all registered students
2. See registration dates and sample counts
3. Delete students if needed
4. Download attendance CSV

## API Endpoints

### Registration Endpoints
- `POST /api/register-student` - Register new student
- `GET /api/registration-status` - Check registration status
- `POST /api/capture-sample` - Capture face sample
- `POST /api/complete-registration` - Complete registration

### Attendance Endpoints
- `POST /api/mark-attendance` - Mark attendance
- `GET /api/today-attendance` - Get today's count
- `GET /api/today-attendance-log` - Get today's log
- `POST /api/recognize-face` - Recognize face from image

### Management Endpoints
- `GET /api/students` - Get all students
- `POST /api/delete-student` - Delete student
- `GET /api/total-students` - Get total count
- `GET /download` - Download attendance CSV

### WebSocket
- `ws://localhost:8000/ws/camera` - Real-time camera streaming

## Key Improvements

### Before (Original System)
- Separate Python scripts (Registration.py, attendance_system.py)
- Subprocess calls to launch external scripts
- Limited web interface
- No real-time camera streaming
- Manual process management

### After (Integrated System)
- **Single application**: Everything runs through `main.py`
- **Web-based**: Complete web interface for all functionality
- **Real-time**: Live camera streaming via WebSocket
- **Integrated**: No subprocess dependencies
- **User-friendly**: Modern web interface with real-time feedback
- **Maintainable**: Clean separation of concerns

## Technical Details

### Face Recognition
- Uses InsightFace buffalo_s model
- Cosine similarity for face matching
- Multi-sample registration for accuracy
- 0.40 similarity threshold for recognition

### Camera Management
- Automatic camera backend detection
- Real-time face detection and bounding boxes
- Base64 encoding for web transmission
- WebSocket streaming for live preview

### Data Storage
- Pickle files for face embeddings
- CSV for attendance records
- Organized image storage by student name
- Automatic timestamping

## Troubleshooting

### Camera Issues
- Ensure camera permissions are granted
- Check camera is not in use by other applications
- Try different camera backends (automatically handled)

### Model Issues
- First run will download InsightFace model (~100MB)
- Ensure internet connection for model download
- Model cached in user directory for subsequent runs

### Port Issues
- Default port is 8000
- Change port in main.py if needed
- Ensure port is not blocked by firewall

## Security Notes

- CORS enabled for all origins (adjust for production)
- No authentication implemented (add for production use)
- File uploads not implemented (add validation if needed)
- Run with HTTPS in production

## Development

The system is designed to be easily extensible:
- Add new endpoints in main.py
- Create new templates in templates/ directory
- Extend system_camera.py for additional camera features
- Modify face recognition logic as needed

## License

This project is for educational purposes. Ensure compliance with local privacy laws when deploying in production environments.
