#!/usr/bin/env python3
"""
Test script to verify the integrated AI Attendance System
"""

import requests
import time
import json
import os

def test_api_endpoints():
    """Test all API endpoints"""
    base_url = "http://localhost:8000"
    
    print("Testing AI Attendance System Integration...")
    print("=" * 50)
    
    # Test 1: Check if server is running
    try:
        response = requests.get(f"{base_url}/")
        if response.status_code == 200:
            print("✓ Main page accessible")
        else:
            print(f"✗ Main page returned status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("✗ Server not running. Please start: python main.py")
        return False
    
    # Test 2: Test registration page
    try:
        response = requests.get(f"{base_url}/registration")
        if response.status_code == 200:
            print("✓ Registration page accessible")
        else:
            print(f"✗ Registration page returned status {response.status_code}")
    except Exception as e:
        print(f"✗ Registration page error: {e}")
    
    # Test 3: Test attendance page
    try:
        response = requests.get(f"{base_url}/attendance")
        if response.status_code == 200:
            print("✓ Attendance page accessible")
        else:
            print(f"✗ Attendance page returned status {response.status_code}")
    except Exception as e:
        print(f"✗ Attendance page error: {e}")
    
    # Test 4: Test students list page
    try:
        response = requests.get(f"{base_url}/students-list")
        if response.status_code == 200:
            print("✓ Students list page accessible")
        else:
            print(f"✗ Students list page returned status {response.status_code}")
    except Exception as e:
        print(f"✗ Students list page error: {e}")
    
    # Test 5: Test API endpoints
    api_tests = [
        ("/api/today-attendance", "Today's attendance count"),
        ("/api/total-students", "Total students count"),
        ("/api/students", "Students list"),
        ("/api/today-attendance-log", "Today's attendance log"),
    ]
    
    for endpoint, description in api_tests:
        try:
            response = requests.get(f"{base_url}{endpoint}")
            if response.status_code == 200:
                data = response.json()
                if data.get("success"):
                    print(f"✓ {description}")
                else:
                    print(f"✗ {description}: {data.get('message', 'Unknown error')}")
            else:
                print(f"✗ {description}: HTTP {response.status_code}")
        except Exception as e:
            print(f"✗ {description}: {e}")
    
    # Test 6: Test camera access
    try:
        response = requests.get(f"{base_url}/api/test-camera")
        if response.status_code == 200:
            data = response.json()
            if data.get("success"):
                print("✓ Camera access test passed")
            else:
                print(f"✗ Camera access test failed: {data.get('message')}")
        else:
            print(f"✗ Camera access test: HTTP {response.status_code}")
    except Exception as e:
        print(f"✗ Camera access test error: {e}")
    
    print("\n" + "=" * 50)
    print("Integration test completed!")
    print("\nTo start the server, run:")
    print("python main.py")
    print("\nThen visit:")
    print("- Main Dashboard: http://localhost:8000")
    print("- Registration: http://localhost:8000/registration")
    print("- Attendance: http://localhost:8000/attendance")
    print("- Students List: http://localhost:8000/students-list")

if __name__ == "__main__":
    test_api_endpoints()