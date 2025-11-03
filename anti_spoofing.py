# anti_spoofing.py
import cv2
import dlib
import numpy as np
import os
import time
import mediapipe as mp
from skimage import feature


class AntiSpoofingSystem:
    def __init__(self):
        # face detector and landmark predictor
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

        # MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )

        # Webcam
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # storage directory
        self.save_directory = "Person"
        if not os.path.exists(self.save_directory):
            os.makedirs(self.save_directory)

        # smartphone detection (YOLO v4)
        try:
            self.net_smartphone = cv2.dnn.readNet('yolov4.weights', 'PreTrained_yolov4.cfg')
            with open('PreTrained_coco.names', 'r') as f:
                self.classes_smartphone = f.read().strip().split('\n')
        except Exception:
            # if YOLO files are missing, continue without smartphone detection
            self.net_smartphone = None
            self.classes_smartphone = []

        # blink detection params
        self.EAR_THRESHOLD = 0.2
        self.BLINK_CONSEC_FRAMES = 4

        self.left_eye_state = False
        self.right_eye_state = False
        self.left_blink_counter = 0
        self.right_blink_counter = 0

        # smartphone detection state
        self.smartphone_detected = False
        self.smartphone_detection_frame_interval = 10
        self.frame_count = 0

        # student info
        self.student_id = None
        self.student_name = None

    def calculate_ear(self, eye):
        # eye is an array of (x,y) coordinates (pixel coords)
        A = np.linalg.norm(eye[1] - eye[5])
        B = np.linalg.norm(eye[2] - eye[4])
        C = np.linalg.norm(eye[0] - eye[3])
        if C == 0:
            return 0.0
        return (A + B) / (2.0 * C)

    def analyze_texture(self, face_region):
        if face_region is None or face_region.size == 0:
            return False
        try:
            gray_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
            lbp = feature.local_binary_pattern(gray_face, P=8, R=1, method="uniform")
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 58), range=(0, 58))
            lbp_hist = lbp_hist.astype("float")
            lbp_hist /= (lbp_hist.sum() + 1e-5)
            return np.sum(lbp_hist[:10]) > 0.3
        except Exception:
            return False

    def detect_hand_gesture(self, frame):
        if frame is None:
            return False
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)
            return results.multi_hand_landmarks is not None
        except Exception:
            return False

    def detect_smartphone(self, frame):
        # Always increment frame_count (so detection runs at intervals)
        self.frame_count += 1

        if self.net_smartphone is None:
            self.smartphone_detected = False
            return

        # only run detection every N frames
        if (self.frame_count % self.smartphone_detection_frame_interval) != 0:
            return

        try:
            blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (224, 224), swapRB=True, crop=False)
            self.net_smartphone.setInput(blob)
            output_layers_names = self.net_smartphone.getUnconnectedOutLayersNames()
            detections = self.net_smartphone.forward(output_layers_names)

            # YOLO output parsing (support both shapes)
            found = False
            for det in detections:
                # det could be shape (N,85) or similar
                for obj in det:
                    if len(obj) < 6:
                        continue
                    scores = obj[5:]
                    class_id = int(np.argmax(scores))
                    confidence = float(scores[class_id])
                    if confidence > 0.3 and class_id < len(self.classes_smartphone) and self.classes_smartphone[class_id] == 'cell phone':
                        found = True
                        break
                if found:
                    break

            if found:
                self.smartphone_detected = True
                # reset blink counters when phone is present
                self.left_blink_counter = 0
                self.right_blink_counter = 0
            else:
                self.smartphone_detected = False

        except Exception:
            # If the detector fails, do not crash; just assume no phone
            self.smartphone_detected = False

    def detect_blink(self, left_ear, right_ear):
        if self.smartphone_detected:
            self.left_eye_state = False
            self.right_eye_state = False
            self.left_blink_counter = 0
            self.right_blink_counter = 0
            return False

        if left_ear < self.EAR_THRESHOLD:
            if not self.left_eye_state:
                self.left_eye_state = True
        else:
            if self.left_eye_state:
                self.left_eye_state = False
                self.left_blink_counter += 1

        if right_ear < self.EAR_THRESHOLD:
            if not self.right_eye_state:
                self.right_eye_state = True
        else:
            if self.right_eye_state:
                self.right_eye_state = False
                self.right_blink_counter += 1

        if self.left_blink_counter > 0 and self.right_blink_counter > 0:
            # reset after a successful blink-pair
            self.left_blink_counter = 0
            self.right_blink_counter = 0
            return True
        else:
            return False

    def run(self, update_frame_callback=None):
        """
        Main loop.
        If update_frame_callback is provided, frames are passed to it and cv2.imshow is NOT used.
        If update_frame_callback is None, cv2.imshow is used so script can be run standalone.
        """
        blink_count = 0
        hand_gesture_detected = False
        image_captured = False
        last_event_time = time.time()
        event_timeout = 60
        message_displayed = False
        picture_name = None

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    # small sleep to avoid busy loop on camera failure
                    time.sleep(0.05)
                    continue

                # smartphone detection (updates self.smartphone_detected)
                self.detect_smartphone(frame)

                if self.smartphone_detected:
                    cv2.putText(frame, "Mobile phone detected, can't record attendance", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    blink_count = 0
                else:
                    # face processing
                    try:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        faces = self.detector(gray)

                        for face in faces:
                            landmarks = self.predictor(gray, face)
                            # dlib landmark points -> pixel coords
                            leftEye = np.array([(landmarks.part(n).x, landmarks.part(n).y) for n in range(36, 42)], dtype=np.float32)
                            rightEye = np.array([(landmarks.part(n).x, landmarks.part(n).y) for n in range(42, 48)], dtype=np.float32)

                            ear_left = self.calculate_ear(leftEye)
                            ear_right = self.calculate_ear(rightEye)

                            if self.detect_blink(ear_left, ear_right):
                                blink_count += 1

                            cv2.putText(frame, f"Blink Count: {blink_count}", (10, 50),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                            hand_gesture_detected = self.detect_hand_gesture(frame)
                            if hand_gesture_detected:
                                cv2.putText(frame, "Hand Gesture Detected", (10, 100),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                            # crop expanded face region safely
                            x, y, w, h = face.left(), face.top(), face.width(), face.height()
                            y1 = max(y - h // 2, 0)
                            y2 = min(y + 3 * h // 2, frame.shape[0])
                            x1 = max(x - w // 2, 0)
                            x2 = min(x + 3 * w // 2, frame.shape[1])
                            expanded_region = frame[y1:y2, x1:x2]

                            # Only request user to hold still when all checks are True
                            if (blink_count >= 5 and hand_gesture_detected and self.analyze_texture(expanded_region)
                                    and not message_displayed):
                                cv2.putText(frame, "Please hold still for 2 seconds...", (10, 150),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                                # update GUI or local display once before sleep
                                if update_frame_callback:
                                    update_frame_callback(frame)
                                else:
                                    cv2.imshow("Frame", frame)
                                    cv2.waitKey(1)
                                time.sleep(2)
                                message_displayed = True

                            if message_displayed and not image_captured:
                                # ensure expanded_region is valid before saving
                                if expanded_region is not None and expanded_region.size != 0:
                                    timestamp = int(time.time())
                                    picture_name = f"{self.student_id or 'unknown'}_{timestamp}.jpg"
                                    cv2.imwrite(os.path.join(self.save_directory, picture_name), expanded_region)
                                    image_captured = True
                                else:
                                    # region invalid -> continue and don't capture
                                    message_displayed = False

                    except Exception:
                        # don't crash on occasional detection errors
                        pass

                # provide frame to GUI callback if provided (preferred)
                if update_frame_callback:
                    try:
                        update_frame_callback(frame)
                    except Exception:
                        # avoid crashing GUI thread
                        pass
                else:
                    # standalone mode -> show frame in OpenCV window (main thread expected)
                    try:
                        cv2.imshow("Frame", frame)
                    except Exception as e:
                        # print error and continue without crashing
                        print("OpenCV imshow error:", e)

                # break conditions
                if image_captured or (time.time() - last_event_time > event_timeout and not hand_gesture_detected):
                    break
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        finally:
            # cleanup
            try:
                self.cap.release()
            except Exception:
                pass
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

        # post-run summary
        if image_captured and picture_name:
            print(f"Person detected. Face image captured and saved as {picture_name}.")
        elif not hand_gesture_detected:
            print("No real person detected")


if __name__ == "__main__":
    anti_spoofing_system = AntiSpoofingSystem()
    anti_spoofing_system.run()
