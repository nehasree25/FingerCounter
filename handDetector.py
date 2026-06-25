import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
class HandDetector:
    def __init__(self,mode = False, max_hands = 2, detectionCon= 0.7, trackCon = 0.5):
        self.mode = mode
        self.max_hands = max_hands
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.hands = mp_hands.Hands(
                        static_image_mode=self.mode,
                        max_num_hands=self.max_hands,
                        min_detection_confidence=self.detectionCon,
                        min_tracking_confidence=self.trackCon
                    )
        self.mp_draw = mp.solutions.drawing_utils


    def detect_hands(self, img, draw = True):
        h, w, c = img.shape

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb_img)

        if  self.results.multi_hand_landmarks:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )
                cv2.putText(
                    img,
                    "Finger Counter",
                    (440, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )
        return img
    def find_position(self, img, hand_no = 0):
        landmark_list = []
        if self.results.multi_hand_landmarks:
            my_hand = self.results.multi_hand_landmarks[hand_no]
            for id, lm in enumerate(my_hand.landmark):
                h,w,c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                landmark_list.append((id, cx, cy))
        return landmark_list, img
    
    def fingerCounter(self, landmark_list):
        fingers = []
        if len(landmark_list) != 0:
            finger_tips = [4, 8, 12, 16, 20]
            if landmark_list[finger_tips[0]][1] > landmark_list[finger_tips[0]-1][1]:
                fingers.append(1)
            else:
                fingers.append(0)
            for id in range(1,5):
                if landmark_list[finger_tips[id]][2] < landmark_list[finger_tips[id]-2][2]:
                    fingers.append(1)
                else:
                    fingers.append(0)
        return fingers
