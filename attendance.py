"""
Attendance Marking System using face_recognition
Marks student attendance by matching their face against registered encodings
"""

import cv2
import pandas as pd
from datetime import datetime
from face_matcher import face_matcher
import os


class AttendanceMarker:
    """Mark attendance by recognizing student faces"""
    
    def __init__(self, csv_file="attendance.csv"):
        """
        Initialize attendance marker
        
        Args:
            csv_file: Path to attendance CSV file
        """
        self.csv_file = csv_file
        self.attendance_data = self._load_attendance()
    
    def _load_attendance(self):
        """Load existing attendance data or create new file"""
        if os.path.exists(self.csv_file):
            return pd.read_csv(self.csv_file)
        else:
            return pd.DataFrame(columns=["Name", "Date", "Time", "Confidence"])
    
    def mark_attendance(self, name, confidence):
        """
        Mark attendance for a student
        
        Args:
            name: Student name
            confidence: Face matching confidence (0-1)
        
        Returns:
            bool: Success status
        """
        try:
            now = datetime.now()
            date = now.strftime("%Y-%m-%d")
            time = now.strftime("%H:%M:%S")
            
            # Check if already marked today
            today_record = self.attendance_data[
                (self.attendance_data["Name"] == name) & 
                (self.attendance_data["Date"] == date)
            ]
            
            if len(today_record) > 0:
                print(f"⚠️  {name} already marked for {date}")
                return False
            
            # Add new attendance record
            new_record = pd.DataFrame({
                "Name": [name],
                "Date": [date],
                "Time": [time],
                "Confidence": [f"{confidence:.2%}"]
            })
            
            self.attendance_data = pd.concat(
                [self.attendance_data, new_record], 
                ignore_index=True
            )
            
            # Save to CSV
            self.attendance_data.to_csv(self.csv_file, index=False)
            print(f"✓ {name} marked present at {time}")
            return True
        
        except Exception as e:
            print(f"Error marking attendance: {e}")
            return False
    
    def get_attendance_report(self, date=None):
        """
        Get attendance report for a specific date
        
        Args:
            date: Date in format YYYY-MM-DD (default: today)
        
        Returns:
            DataFrame with attendance data
        """
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")
        
        report = self.attendance_data[self.attendance_data["Date"] == date]
        return report
    
    def get_student_statistics(self, student_name):
        """Get attendance statistics for a student"""
        records = self.attendance_data[self.attendance_data["Name"] == student_name]
        
        total_days = len(records)
        total_students = len(self.attendance_data["Name"].unique())
        
        return {
            "name": student_name,
            "total_days_present": total_days,
            "attendance_records": records.to_dict(orient="records")
        }


# Live Attendance Marking
def mark_attendance_live(attendance_marker=None):
    """
    Real-time attendance marking using webcam
    
    Processes webcam frames and marks attendance when face is recognized
    """
    if attendance_marker is None:
        attendance_marker = AttendanceMarker()
    
    # Reload faces to get latest registrations
    face_matcher.reload_faces()
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Cannot access webcam")
        return
    
    marked_students = set()  # Track students marked in this session
    
    print("🎥 Starting live attendance marking...")
    print("Press 'q' to exit, 'r' to reset marked students")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Find face match
            result = face_matcher.find_match(frame)
            
            # Draw results on frame
            if result["match_found"] and result["distance"] < 0.6:
                name = result["name"]
                confidence = result["confidence"]
                color = (0, 255, 0)  # Green for match
                status = f"✓ {name} ({confidence:.2%})"
                
                # Mark attendance if not already marked
                if name not in marked_students:
                    marked_students.add(name)
                    attendance_marker.mark_attendance(name, confidence)
            else:
                color = (0, 0, 255)  # Red for no match
                status = "No student detected"
            
            # Draw status on frame
            cv2.putText(frame, status, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Draw face rectangles
            if result["face_locations"]:
                for (top, right, bottom, left) in result["face_locations"]:
                    # Scale back up from resized frame
                    top *= 4
                    right *= 4
                    bottom *= 4
                    left *= 4
                    
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Show frame
            cv2.imshow("Attendance Marking", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                marked_students.clear()
                print("🔄 Reset - Ready to mark again")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✅ Session ended. Marked {len(marked_students)} students")


if __name__ == "__main__":
    # Example usage
    print("AI Attendance System - Live Marking Mode\n")
    
    attendance = AttendanceMarker()
    
    # Show today's attendance
    today_report = attendance.get_attendance_report()
    print("Today's Attendance:")
    print(today_report.to_string(index=False))
    print()
    
    # Start live marking
    mark_attendance_live(attendance)
