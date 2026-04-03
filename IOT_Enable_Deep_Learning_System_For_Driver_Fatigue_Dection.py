import cv2
import mediapipe as mp
from scipy.spatial import distance
import requests
import pygame
import threading
import time
import numpy as np
import math
import pandas as pd
import os

# Initialize pygame mixer for sound
pygame.mixer.init()
try:
    alarm_sound = pygame.mixer.Sound('drowsy.wav')
    print("🔊 Alarm sound loaded successfully")
except pygame.error:
    print("⚠️ Warning: drowsy.wav not found. No sound will play.")
    alarm_sound = None

driver_data = {
    "driver_id": "DRI001",
    "gender": "Male",
    "age": 22,
    "car_number": "MH 09 AM 1234"
}

mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Improved thresholds for better detection
EAR_THRESHOLD = 0.25
MAR_THRESHOLD = 0.8
CONSECUTIVE_FRAMES_YAWN = 45
CONSECUTIVE_FRAMES_DROWSY = 60
CONSECUTIVE_FRAMES_SLEEPING = 120

# ULTRA-SENSITIVE HEAD TURN SETTINGS
HEAD_TURN_THRESHOLD = 0.02
HEAD_DISTRACTION_THRESHOLD = 0.08
HEAD_TURN_FRAMES_ALARM = 60
HEAD_CENTER_THRESHOLD_FOR_YAWN = 0.03

frame_counter_drowsy = 0
frame_counter_sleeping = 0
frame_counter_yawn = 0
frame_counter_yawn_cooldown = 0
frame_counter_head_direction = 0
yawn_alert_shown = False
yawn_cooldown_frames = 30
yawn_detected_time = 0

# Alarm control variables
is_alarm_playing = False
alarm_thread = None
stop_alarm = False


def capture_drowsy_image(frame):
    """Capture and save drowsy driver image"""
    try:
        timestamp = int(time.time())
        image_filename = f"drowsy_driver_{driver_data['driver_id']}_{timestamp}.jpg"

        # Create directory if it doesn't exist
        os.makedirs("drowsy_images", exist_ok=True)
        image_path = os.path.join("drowsy_images", image_filename)

        # Save the frame
        cv2.imwrite(image_path, frame)
        print(f"📸 Drowsy image saved: {image_path}")

        return image_path
    except Exception as e:
        print(f"❌ Error saving drowsy image: {e}")
        return None


def send_data_to_server(driver_info):
    url = 'http://127.0.0.1:5000/save_data'
    try:
        response = requests.post(url, json=driver_info, timeout=2)
        if response.status_code == 200:
            print("✅ Driver data sent to the server.")
        else:
            print("⚠️ Failed to send data to server.")
    except requests.exceptions.RequestException as e:
        print(f"⚠️ Error sending data to server: {e}")


def play_alarm_continuously():
    """Play alarm sound continuously until stopped"""
    global is_alarm_playing, stop_alarm
    is_alarm_playing = True

    while not stop_alarm and alarm_sound:
        try:
            alarm_sound.play()
            time.sleep(1)
        except:
            print("⚠️ Error playing alarm sound")
            break

    is_alarm_playing = False


def start_alarm():
    """Start the alarm in a separate thread"""
    global alarm_thread, stop_alarm, is_alarm_playing

    if not is_alarm_playing and alarm_sound:
        stop_alarm = False
        alarm_thread = threading.Thread(target=play_alarm_continuously)
        alarm_thread.daemon = True
        alarm_thread.start()


def stop_alarm_sound():
    """Stop the alarm"""
    global stop_alarm, is_alarm_playing

    if is_alarm_playing:
        stop_alarm = True
        pygame.mixer.stop()


def calculate_EAR(eye_points):
    A = distance.euclidean(eye_points[1], eye_points[5])
    B = distance.euclidean(eye_points[2], eye_points[4])
    C = distance.euclidean(eye_points[0], eye_points[3])
    EAR = (A + B) / (2 * C)
    return EAR


def calculate_MAR_enhanced(mouth_points):
    """Much more sensitive MAR calculation for better yawn detection"""
    try:
        A = distance.euclidean(mouth_points[1], mouth_points[7])
        B = distance.euclidean(mouth_points[2], mouth_points[6])
        C = distance.euclidean(mouth_points[3], mouth_points[5])
        D = distance.euclidean(mouth_points[0], mouth_points[4])
        E = distance.euclidean(mouth_points[8], mouth_points[11])
        F = distance.euclidean(mouth_points[9], mouth_points[10])

        if D > 0:
            vertical_avg = (A + B + C + E + F) / 5.0
            MAR = vertical_avg / D
        else:
            MAR = 0

        MAR = MAR * 1.5
        return MAR
    except:
        return 0


def get_head_direction_ultra_sensitive(face_landmarks, frame_width, frame_height):
    """Ultra-sensitive head direction detection"""
    try:
        nose_tip = face_landmarks.landmark[1]
        nose_bridge = face_landmarks.landmark[6]
        left_eye_outer = face_landmarks.landmark[33]
        right_eye_outer = face_landmarks.landmark[362]
        left_cheek = face_landmarks.landmark[234]
        right_cheek = face_landmarks.landmark[454]

        nose_x = nose_tip.x * frame_width
        nose_bridge_x = nose_bridge.x * frame_width
        left_eye_x = left_eye_outer.x * frame_width
        right_eye_x = right_eye_outer.x * frame_width
        left_cheek_x = left_cheek.x * frame_width
        right_cheek_x = right_cheek.x * frame_width

        eye_center_x = (left_eye_x + right_eye_x) / 2
        cheek_center_x = (left_cheek_x + right_cheek_x) / 2
        face_center_x = (eye_center_x + cheek_center_x) / 2

        nose_deviation_1 = (nose_x - eye_center_x) / frame_width
        nose_deviation_2 = (nose_bridge_x - face_center_x) / frame_width
        nose_deviation = (nose_deviation_1 * 0.7 + nose_deviation_2 * 0.3)

        if abs(nose_deviation) <= HEAD_TURN_THRESHOLD:
            return "CENTER", abs(nose_deviation), "NORMAL"
        elif nose_deviation > HEAD_TURN_THRESHOLD:
            if nose_deviation > HEAD_DISTRACTION_THRESHOLD:
                return "RIGHT", abs(nose_deviation), "DISTRACTED"
            else:
                return "RIGHT", abs(nose_deviation), "TALKING"
        else:
            if abs(nose_deviation) > HEAD_DISTRACTION_THRESHOLD:
                return "LEFT", abs(nose_deviation), "DISTRACTED"
            else:
                return "LEFT", abs(nose_deviation), "TALKING"

    except Exception as e:
        return "CENTER", 0, "NORMAL"


def draw_driver_body_skeleton_with_frame(frame, face_landmarks, pose_landmarks=None):
    """Draw complete driver body skeleton with square frame around head and body border"""
    h, w = frame.shape[:2]

    nose_tip = face_landmarks.landmark[1]
    left_eye = face_landmarks.landmark[33]
    right_eye = face_landmarks.landmark[362]
    mouth_center = face_landmarks.landmark[13]
    chin = face_landmarks.landmark[18]
    forehead = face_landmarks.landmark[10]

    nose_x, nose_y = int(nose_tip.x * w), int(nose_tip.y * h)
    left_eye_x, left_eye_y = int(left_eye.x * w), int(left_eye.y * h)
    right_eye_x, right_eye_y = int(right_eye.x * w), int(right_eye.y * h)
    mouth_x, mouth_y = int(mouth_center.x * w), int(mouth_center.y * h)
    chin_x, chin_y = int(chin.x * w), int(chin.y * h)
    forehead_x, forehead_y = int(forehead.x * w), int(forehead.y * h)

    head_center_x = (left_eye_x + right_eye_x) // 2
    head_center_y = (forehead_y + chin_y) // 2
    face_width = abs(right_eye_x - left_eye_x) * 2.8
    face_height = abs(chin_y - forehead_y) * 1.8
    square_size = int(max(face_width, face_height))

    frame_x1 = int(head_center_x - square_size // 2)
    frame_y1 = int(head_center_y - square_size // 2)
    frame_x2 = int(head_center_x + square_size // 2)
    frame_y2 = int(head_center_y + square_size // 2)

    thickness = 3
    corner_length = 25

    cv2.rectangle(frame, (frame_x1, frame_y1), (frame_x2, frame_y2), (0, 255, 0), thickness)

    cv2.line(frame, (frame_x1, frame_y1), (frame_x1 + corner_length, frame_y1), (0, 255, 255), thickness + 1)
    cv2.line(frame, (frame_x1, frame_y1), (frame_x1, frame_y1 + corner_length), (0, 255, 255), thickness + 1)
    cv2.line(frame, (frame_x2, frame_y1), (frame_x2 - corner_length, frame_y1), (0, 255, 255), thickness + 1)
    cv2.line(frame, (frame_x2, frame_y1), (frame_x2, frame_y1 + corner_length), (0, 255, 255), thickness + 1)
    cv2.line(frame, (frame_x1, frame_y2), (frame_x1 + corner_length, frame_y2), (0, 255, 255), thickness + 1)
    cv2.line(frame, (frame_x1, frame_y2), (frame_x1, frame_y2 - corner_length), (0, 255, 255), thickness + 1)
    cv2.line(frame, (frame_x2, frame_y2), (frame_x2 - corner_length, frame_y2), (0, 255, 255), thickness + 1)
    cv2.line(frame, (frame_x2, frame_y2), (frame_x2, frame_y2 - corner_length), (0, 255, 255), thickness + 1)

    inner_circle_radius = square_size // 3
    cv2.circle(frame, (head_center_x, head_center_y), inner_circle_radius, (255, 165, 0), 2)
    cv2.putText(frame, "MOUTH TRACKING", (head_center_x - 60, head_center_y + inner_circle_radius + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 165, 0), 1)

    skeleton_color = (255, 255, 0)
    skeleton_thickness = 2
    body_border_color = (255, 0, 255)

    cv2.circle(frame, (head_center_x, head_center_y), square_size // 4, skeleton_color, skeleton_thickness)
    cv2.circle(frame, (left_eye_x, left_eye_y), 4, skeleton_color, skeleton_thickness)
    cv2.circle(frame, (right_eye_x, right_eye_y), 4, skeleton_color, skeleton_thickness)
    cv2.line(frame, (left_eye_x, left_eye_y), (right_eye_x, right_eye_y), skeleton_color, 1)
    cv2.circle(frame, (nose_x, nose_y), 2, skeleton_color, -1)
    cv2.line(frame, (head_center_x, head_center_y), (nose_x, nose_y), skeleton_color, 1)
    cv2.circle(frame, (mouth_x, mouth_y), 3, skeleton_color, skeleton_thickness)
    cv2.line(frame, (head_center_x, forehead_y), (head_center_x, chin_y), skeleton_color, 1)

    neck_x, neck_y = head_center_x, chin_y + 20
    shoulder_width = square_size
    left_shoulder_x, left_shoulder_y = neck_x - shoulder_width // 2, neck_y + 30
    right_shoulder_x, right_shoulder_y = neck_x + shoulder_width // 2, neck_y + 30
    torso_bottom_x, torso_bottom_y = neck_x, neck_y + 200
    left_elbow_x, left_elbow_y = left_shoulder_x - 40, left_shoulder_y + 80
    right_elbow_x, right_elbow_y = right_shoulder_x + 40, right_shoulder_y + 80
    left_hand_x, left_hand_y = left_elbow_x - 20, left_elbow_y + 80
    right_hand_x, right_hand_y = right_elbow_x + 20, right_elbow_y + 80

    cv2.line(frame, (head_center_x, chin_y), (neck_x, neck_y), skeleton_color, skeleton_thickness)
    cv2.line(frame, (left_shoulder_x, left_shoulder_y), (right_shoulder_x, right_shoulder_y), skeleton_color,
             skeleton_thickness)
    cv2.line(frame, (neck_x, neck_y), (left_shoulder_x, left_shoulder_y), skeleton_color, skeleton_thickness)
    cv2.line(frame, (neck_x, neck_y), (right_shoulder_x, right_shoulder_y), skeleton_color, skeleton_thickness)
    cv2.line(frame, (neck_x, neck_y), (torso_bottom_x, torso_bottom_y), skeleton_color, skeleton_thickness)
    cv2.line(frame, (left_shoulder_x, left_shoulder_y), (left_elbow_x, left_elbow_y), skeleton_color,
             skeleton_thickness)
    cv2.line(frame, (left_elbow_x, left_elbow_y), (left_hand_x, left_hand_y), skeleton_color, skeleton_thickness)
    cv2.line(frame, (right_shoulder_x, right_shoulder_y), (right_elbow_x, right_elbow_y), skeleton_color,
             skeleton_thickness)
    cv2.line(frame, (right_elbow_x, right_elbow_y), (right_hand_x, right_hand_y), skeleton_color, skeleton_thickness)

    joints = [(neck_x, neck_y), (left_shoulder_x, left_shoulder_y), (right_shoulder_x, right_shoulder_y),
              (left_elbow_x, left_elbow_y), (right_elbow_x, right_elbow_y),
              (left_hand_x, left_hand_y), (right_hand_x, right_hand_y), (torso_bottom_x, torso_bottom_y)]

    for joint in joints:
        cv2.circle(frame, joint, 5, skeleton_color, -1)

    body_margin = 50
    body_frame_x1 = min(left_hand_x, left_elbow_x, left_shoulder_x) - body_margin
    body_frame_y1 = frame_y1 - 20
    body_frame_x2 = max(right_hand_x, right_elbow_x, right_shoulder_x) + body_margin
    body_frame_y2 = torso_bottom_y + body_margin

    body_frame_x1 = max(0, body_frame_x1)
    body_frame_y1 = max(0, body_frame_y1)
    body_frame_x2 = min(w, body_frame_x2)
    body_frame_y2 = min(h, body_frame_y2)

    cv2.rectangle(frame, (body_frame_x1, body_frame_y1), (body_frame_x2, body_frame_y2), body_border_color, 2)

    body_corner_length = 40
    cv2.line(frame, (body_frame_x1, body_frame_y1), (body_frame_x1 + body_corner_length, body_frame_y1), (0, 255, 255),
             3)
    cv2.line(frame, (body_frame_x1, body_frame_y1), (body_frame_x1, body_frame_y1 + body_corner_length), (0, 255, 255),
             3)
    cv2.line(frame, (body_frame_x2, body_frame_y1), (body_frame_x2 - body_corner_length, body_frame_y1), (0, 255, 255),
             3)
    cv2.line(frame, (body_frame_x2, body_frame_y1), (body_frame_x2, body_frame_y1 + body_corner_length), (0, 255, 255),
             3)
    cv2.line(frame, (body_frame_x1, body_frame_y2), (body_frame_x1 + body_corner_length, body_frame_y2), (0, 255, 255),
             3)
    cv2.line(frame, (body_frame_x1, body_frame_y2), (body_frame_x1, body_frame_y2 - body_corner_length), (0, 255, 255),
             3)
    cv2.line(frame, (body_frame_x2, body_frame_y2), (body_frame_x2 - body_corner_length, body_frame_y2), (0, 255, 255),
             3)
    cv2.line(frame, (body_frame_x2, body_frame_y2), (body_frame_x2, body_frame_y2 - body_corner_length), (0, 255, 255),
             3)

    cv2.putText(frame, "HEAD TRACKING ZONE", (frame_x1, frame_y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.putText(frame, "DRIVER BODY CAPTURE ZONE", (body_frame_x1, body_frame_y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, body_border_color, 2)

    return frame_x1, frame_y1, frame_x2, frame_y2, body_frame_x1, body_frame_y1, body_frame_x2, body_frame_y2


# Main execution starts here
cap = cv2.VideoCapture(0)

# List to store all the captured data for EDA
eda_data_list = []
start_time = time.time()

if not cap.isOpened():
    print("❌ Error: Could not open camera")
    exit()

print("\n" + "=" * 70)
print("🚗 Advanced Driver Drowsiness Detection System (No Hardware)")
print("=" * 70)
print("Features: Enhanced Yawn Detection (1.5s) + Ultra-Sensitive Head Direction")
print("Press 'q' to quit | Press 's' to stop alarm")
print("=" * 70 + "\n")

# Initialize head direction variables outside the main loop
head_direction = "CENTER"
head_deviation = 0
head_status = "NORMAL"

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        pose_results = pose.process(rgb_frame)

        driver_alert = True
        eyes_open = True
        currently_yawning = False
        avg_EAR = 0
        MAR = 0
        yawn_detection_enabled = False

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                draw_driver_body_skeleton_with_frame(frame, face_landmarks,
                                                     pose_results.pose_landmarks if pose_results.pose_landmarks else None)

                head_direction, head_deviation, head_status = get_head_direction_ultra_sensitive(
                    face_landmarks, frame.shape[1], frame.shape[0])

                left_eye_points = [(face_landmarks.landmark[i].x, face_landmarks.landmark[i].y)
                                   for i in [33, 160, 158, 133, 153, 144]]
                right_eye_points = [(face_landmarks.landmark[i].x, face_landmarks.landmark[i].y)
                                    for i in [362, 385, 387, 263, 373, 380]]
                mouth_points = [(face_landmarks.landmark[i].x, face_landmarks.landmark[i].y)
                                for i in [61, 84, 17, 18, 200, 199, 175, 0, 269, 270, 267, 271]]

                left_eye = [(int(x * frame.shape[1]), int(y * frame.shape[0])) for x, y in left_eye_points]
                right_eye = [(int(x * frame.shape[1]), int(y * frame.shape[0])) for x, y in right_eye_points]
                mouth = [(int(x * frame.shape[1]), int(y * frame.shape[0])) for x, y in mouth_points]

                if len(left_eye) == 6 and len(right_eye) == 6:
                    left_EAR = calculate_EAR(left_eye)
                    right_EAR = calculate_EAR(right_eye)
                    avg_EAR = (left_EAR + right_EAR) / 2.0

                    cv2.putText(frame, f"EAR: {avg_EAR:.3f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255),
                                2)

                    if avg_EAR < EAR_THRESHOLD:
                        eyes_open = False
                        frame_counter_drowsy += 1
                        frame_counter_sleeping += 1
                        driver_alert = False

                        if frame_counter_sleeping >= CONSECUTIVE_FRAMES_SLEEPING:
                            cv2.putText(frame, "DRIVER IS SLEEPING!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                        (0, 0, 255), 2)
                            start_alarm()
                            send_data_to_server(driver_data)
                            capture_drowsy_image(frame)

                        elif frame_counter_drowsy >= CONSECUTIVE_FRAMES_DROWSY:
                            cv2.putText(frame, "DROWSINESS DETECTED!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                        (0, 255, 255), 2)
                            start_alarm()
                            capture_drowsy_image(frame)

                    else:
                        eyes_open = True
                        frame_counter_drowsy = 0
                        frame_counter_sleeping = 0

                if len(mouth) >= 8 and eyes_open:
                    MAR = calculate_MAR_enhanced(mouth)

                    if head_deviation <= HEAD_CENTER_THRESHOLD_FOR_YAWN:
                        yawn_detection_enabled = True
                        cv2.putText(frame, f"MAR: {MAR:.2f}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255),
                                    2)

                        if MAR > MAR_THRESHOLD and frame_counter_yawn_cooldown == 0:
                            frame_counter_yawn += 1
                            currently_yawning = True

                            yawn_time = frame_counter_yawn / 30.0
                            progress_bar_width = int((frame_counter_yawn / CONSECUTIVE_FRAMES_YAWN) * 200)
                            cv2.rectangle(frame, (10, 180), (210, 200), (50, 50, 50), -1)
                            cv2.rectangle(frame, (10, 180), (10 + progress_bar_width, 200), (0, 165, 255), -1)
                            cv2.putText(frame, f"Yawn Progress: {yawn_time:.1f}s/1.5s", (10, 175),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

                            if frame_counter_yawn >= CONSECUTIVE_FRAMES_YAWN:
                                cv2.putText(frame, "YAWNING DETECTED - FATIGUE WARNING!", (10, 90),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                                print(f"⚠️ YAWNING DETECTED AFTER 1.5s! - MAR: {MAR:.2f}")
                                yawn_alert_shown = True
                                yawn_detected_time = time.time()
                                frame_counter_yawn_cooldown = yawn_cooldown_frames
                                frame_counter_yawn = 0
                                start_alarm()
                                send_data_to_server(driver_data)
                                capture_drowsy_image(frame)
                        else:
                            if MAR <= MAR_THRESHOLD:
                                frame_counter_yawn = 0
                                if time.time() - yawn_detected_time > 3:
                                    currently_yawning = False

                        if frame_counter_yawn_cooldown > 0:
                            frame_counter_yawn_cooldown -= 1
                            cooldown_progress = (yawn_cooldown_frames - frame_counter_yawn_cooldown) / yawn_cooldown_frames
                            cv2.rectangle(frame, (10, 205), (210, 220), (100, 100, 100), -1)
                            cv2.rectangle(frame, (10, 205), (10 + int(200 * cooldown_progress), 220), (255, 255, 0), -1)
                            cv2.putText(frame, f"Yawn Cooldown: {frame_counter_yawn_cooldown // 30}s", (10, 235),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                    else:
                        yawn_detection_enabled = False
                        frame_counter_yawn = 0
                        currently_yawning = False
                        cv2.putText(frame, f"MAR: {MAR:.2f} (YAWN DISABLED)", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                    (128, 128, 128), 2)
                        cv2.putText(frame, "YAWN DETECTION DISABLED - HEAD NOT CENTERED", (10, 140),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

                if head_direction != "CENTER" and eyes_open:
                    frame_counter_head_direction += 1
                    head_time = frame_counter_head_direction / 30.0

                    if frame_counter_head_direction >= HEAD_TURN_FRAMES_ALARM:
                        if head_status == "DISTRACTED":
                            cv2.putText(frame, "DISTRACTED - LOOKING AWAY!", (10, frame.shape[0] - 110),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                            cv2.putText(frame, f"Looking {head_direction} for {head_time:.1f}s",
                                        (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                            start_alarm()
                            send_data_to_server(driver_data)
                            capture_drowsy_image(frame)

                        elif head_status == "TALKING":
                            cv2.putText(frame, f"PROLONGED TALKING - LOOKING {head_direction}!",
                                        (10, frame.shape[0] - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
                            cv2.putText(frame, f"Looking {head_direction} for {head_time:.1f}s",
                                        (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)

                    center_x = frame.shape[1] // 2
                    if head_direction == "LEFT":
                        if frame_counter_head_direction >= HEAD_TURN_FRAMES_ALARM:
                            arrow_color = (0, 0, 255) if head_status == "DISTRACTED" else (255, 165, 0)
                        else:
                            arrow_color = (255, 255, 0)
                        cv2.arrowedLine(frame, (center_x, 50), (center_x - 100, 50), arrow_color, 5)
                        cv2.putText(frame, f"← LEFT ({head_status}) {head_time:.1f}s", (center_x - 230, 45),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, arrow_color, 2)
                    elif head_direction == "RIGHT":
                        if frame_counter_head_direction >= HEAD_TURN_FRAMES_ALARM:
                            arrow_color = (0, 0, 255) if head_status == "DISTRACTED" else (255, 165, 0)
                        else:
                            arrow_color = (255, 255, 0)
                        cv2.arrowedLine(frame, (center_x, 50), (center_x + 100, 50), arrow_color, 5)
                        cv2.putText(frame, f"RIGHT → ({head_status}) {head_time:.1f}s", (center_x + 110, 45),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, arrow_color, 2)
                else:
                    frame_counter_head_direction = 0

                for point in left_eye + right_eye:
                    cv2.circle(frame, point, 2, (0, 255, 0), -1)

                for i, point in enumerate(mouth):
                    if i < 4:
                        color = (255, 100, 255)
                    elif i < 8:
                        color = (200, 255, 100)
                    else:
                        color = (100, 100, 255)
                    cv2.circle(frame, point, 3, color, -1)

                current_time = time.time() - start_time
                eda_data_list.append({
                    'timestamp': current_time,
                    'ear': avg_EAR,
                    'mar': MAR,
                    'head_direction': head_direction,
                    'head_status': head_status,
                    'yawn_detection_enabled': yawn_detection_enabled
                })

        if not eyes_open:
            if frame_counter_sleeping >= CONSECUTIVE_FRAMES_SLEEPING:
                cv2.putText(frame, "DRIVER IS SLEEPING!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            elif frame_counter_drowsy >= CONSECUTIVE_FRAMES_DROWSY:
                cv2.putText(frame, "DROWSINESS DETECTED!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        elif currently_yawning or frame_counter_yawn_cooldown > 0:
            if frame_counter_yawn_cooldown > 0:
                cv2.putText(frame, "YAWN DETECTED - FATIGUE WARNING", (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 165, 255), 2)
        elif head_status == "DISTRACTED" and frame_counter_head_direction >= HEAD_TURN_FRAMES_ALARM:
            pass
        elif head_direction != "CENTER" and head_status == "TALKING" and frame_counter_head_direction >= HEAD_TURN_FRAMES_ALARM:
            pass
        else:
            cv2.putText(frame, "Driver is Alert", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            stop_alarm_sound()

        # ============ WHITE BACKGROUND DRIVER INFO PANEL (Bottom Left) ============
        info_y_start = frame.shape[0] - 170
        # White background
        cv2.rectangle(frame, (10, info_y_start - 10), (450, frame.shape[0] - 10), (255, 255, 255), -1)
        # Border
        cv2.rectangle(frame, (10, info_y_start - 10), (450, frame.shape[0] - 10), (0, 0, 0), 2)

        # Bold black text
        cv2.putText(frame, f"Driver ID: {driver_data['driver_id']}", (15, info_y_start + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(frame, f"Car: {driver_data['car_number']}", (15, info_y_start + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(frame, f"Age: {driver_data['age']} | Gender: {driver_data['gender']}",
                    (15, info_y_start + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(frame, f"Head: {head_direction} ({head_deviation:.3f}) - {head_status}",
                    (15, info_y_start + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        yawn_status_text = "ENABLED" if yawn_detection_enabled else "DISABLED"
        yawn_status_color = (0, 128, 0) if yawn_detection_enabled else (0, 0, 255)
        cv2.putText(frame, f"Yawn Detection: {yawn_status_text}",
                    (15, info_y_start + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, yawn_status_color, 2)

        # ============ WHITE BACKGROUND SYSTEM STATUS PANEL (Top Right) ============
        status_x_start = frame.shape[1] - 250
        # White background
        cv2.rectangle(frame, (status_x_start, 10), (frame.shape[1] - 10, 190), (255, 255, 255), -1)
        # Border
        cv2.rectangle(frame, (status_x_start, 10), (frame.shape[1] - 10, 190), (0, 0, 0), 2)

        cv2.putText(frame, "SYSTEM STATUS", (status_x_start + 10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Eyes status
        if eyes_open:
            eye_color = (0, 128, 0)
            eye_status = "OPEN"
        else:
            eye_color = (0, 0, 255)
            eye_status = "CLOSED"
        cv2.putText(frame, f"Eyes: {eye_status}", (status_x_start + 10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, eye_color, 2)

        # Mouth status
        if currently_yawning or frame_counter_yawn_cooldown > 0:
            if frame_counter_yawn > 0:
                mouth_color = (255, 0, 255)
                mouth_status = "YAWNING"
            else:
                mouth_color = (255, 140, 0)
                mouth_status = "POST-YAWN"
        elif not yawn_detection_enabled:
            mouth_color = (128, 128, 128)
            mouth_status = "HEAD TURNED"
        else:
            mouth_color = (0, 128, 0)
            mouth_status = "NORMAL"
        cv2.putText(frame, f"Mouth: {mouth_status}", (status_x_start + 10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, mouth_color, 2)

        # Head direction status
        if head_direction == "CENTER":
            head_color = (0, 128, 0)
            head_display = "CENTER"
        elif frame_counter_head_direction >= HEAD_TURN_FRAMES_ALARM:
            if head_status == "DISTRACTED":
                head_color = (0, 0, 255)
                head_display = f"{head_direction}-ALARM"
            else:
                head_color = (255, 140, 0)
                head_display = f"{head_direction}-ALARM"
        elif head_status == "DISTRACTED":
            head_color = (255, 0, 255)
            head_display = f"{head_direction}-DIST"
        elif head_status == "TALKING":
            head_color = (255, 255, 0)
            head_display = f"{head_direction}-TALK"
        else:
            head_color = (255, 255, 0)
            head_display = head_direction

        cv2.putText(frame, f"Head: {head_display}", (status_x_start + 10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, head_color, 2)

        # Alarm status
        if is_alarm_playing:
            alarm_color = (0, 0, 255)
            alarm_status = "ACTIVE"
        else:
            alarm_color = (0, 128, 0)
            alarm_status = "OFF"
        cv2.putText(frame, f"Alarm: {alarm_status}", (status_x_start + 10, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, alarm_color, 2)

        # Overall system status
        if not eyes_open:
            overall_color = (0, 0, 255)
            overall_status = "DANGER"
        elif currently_yawning or frame_counter_yawn_cooldown > 0:
            overall_color = (255, 140, 0)
            overall_status = "FATIGUE"
        elif frame_counter_head_direction >= HEAD_TURN_FRAMES_ALARM:
            if head_status == "DISTRACTED":
                overall_color = (255, 0, 255)
                overall_status = "DISTRACTED"
            else:
                overall_color = (255, 255, 0)
                overall_status = "TALKING"
        elif head_status == "DISTRACTED":
            overall_color = (255, 0, 255)
            overall_status = "DISTRACTED"
        elif head_status == "TALKING":
            overall_color = (255, 255, 0)
            overall_status = "TALKING"
        else:
            overall_color = (0, 128, 0)
            overall_status = "SAFE"

        cv2.putText(frame, f"Status: {overall_status}", (status_x_start + 10, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, overall_color, 2)

        # Risk level indicator
        if overall_status == "DANGER":
            risk_level = "HIGH"
            risk_color = (0, 0, 255)
        elif overall_status in ["FATIGUE", "DISTRACTED"]:
            risk_level = "MEDIUM"
            risk_color = (255, 140, 0)
        elif overall_status == "TALKING":
            risk_level = "LOW"
            risk_color = (255, 255, 0)
        else:
            risk_level = "NONE"
            risk_color = (0, 128, 0)

        cv2.putText(frame, f"Risk: {risk_level}", (status_x_start + 10, 185),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, risk_color, 2)

        # Instructions
        cv2.putText(frame, "Press 'q' to quit | 's' to stop alarm",
                    (10, frame.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # DISPLAY THE WINDOW
        cv2.imshow('🚗 Driver Drowsiness Detection System', frame)

        # KEY HANDLING
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            stop_alarm_sound()
            print("🔇 Alarm manually stopped")

except KeyboardInterrupt:
    print("\n⚠️ System Interrupted by User")

finally:
    if eda_data_list:
        print("💾 Saving EDA data to CSV...")
        df = pd.DataFrame(eda_data_list)
        df.to_csv('drowsiness_eda_data.csv', index=False)
        print("✅ Successfully saved drowsiness_eda_data.csv")

    stop_alarm_sound()
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()
    print("🚗 Driver Drowsiness Detection System Stopped")
    print("=" * 70)