import cv2
import uuid
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

while True:
  ret, frame = cap.read()
  cv2.imshow('frame', frame)
  
  
  keyin = cv2.waitKey(1) & 0xFF

  if keyin == ord('q'):
    break
  elif keyin == ord('s'):
    cv2.imwrite('{}.jpg'.format(uuid.uuid1()), frame)

cap.release()
cv2.destroyAllWindows()
