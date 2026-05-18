import cv2
import numpy as np

cap = cv2.VideoCapture('./cars_motorway.mp4')

object_background_subtractor = cv2.createBackgroundSubtractorMOG2(history=4)
kernel = np.ones((3, 3), np.uint8)
kernel2 = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    fmask = object_background_subtractor.apply(frame)
    _, fmask = cv2.threshold(fmask, 20, 255, cv2.THRESH_BINARY)
    #fmask = cv2.morphologyEx(fmask, cv2.MORPH_OPEN, kernel)
    fmask = cv2.erode(fmask, kernel, iterations=1)
    fmask = cv2.dilate(fmask, kernel, iterations=6)
    
    
    contours, _ = cv2.findContours(fmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    FrameCopy = frame.copy()

    for cnt in contours:
        if cv2.contourArea(cnt) > 50000:
            x, y, w, h = cv2.boundingRect(cnt)

            cv2.rectangle(FrameCopy, (x, y), (x + w, y + h), (0, 0, 255), 2)

            cv2.putText(FrameCopy, 'Car Detected', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 2)

    #cv2.imshow('fmask', fmask)
    cv2.imshow('Car Detection', FrameCopy)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cap.destroyAllWindows()