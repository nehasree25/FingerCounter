import numpy as np
import cv2 
import time
import mediapipe as mp
from handDetector import HandDetector
import time
import os

folderPath  = "images"
myList = os.listdir(folderPath)
overlayList = []
for impath in myList:
    image = cv2.imread(f'{folderPath}/{impath}')
    overlayList.append(image)

cap = cv2.VideoCapture(0)
detector = HandDetector()
pTime = 0
while True:
    success, img = cap.read()
    if not success:
        break

    cTime = time.time()
    fps = 1 / (cTime - pTime) if cTime - pTime > 0 else 0
    pTime = cTime
    cv2.putText(
        img,
        f'FPS: {int(fps)}',
        (30, 400),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        3
    )

    img = detector.detect_hands(img)  
    lm_list, img = detector.find_position(img)    

    fingerlist = detector.fingerCounter(lm_list)

    if len(fingerlist) != 0:
        count = sum(fingerlist)          # Number of fingers (0-5)
        overimg = cv2.resize(overlayList[count], (200, 200))
        img[0:200, 0:200] = overimg
    

    cv2.imshow("Finger Counter", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break
cap.release()
cv2.destroyAllWindows()