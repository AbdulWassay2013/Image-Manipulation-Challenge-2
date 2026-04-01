import cv2


f_c = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error Could Not Open the Webcam")
    exit()
while True:
    
    ret,frame = cap.read()
    if not ret:
        print("Error Failed To capture Image")
        break
    
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    faces = f_c.detectMultiScale(gray , scaleFactor = 1.1,minNeighbors = 6,minSize = (30,30))

    for (x,y,w,h) in faces:
        cv2.rectangle(frame , (x,y),(x+w,y+h),(255,255,0),2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame,f'People Count: {len(faces)}',(10,30),font,1,(0,255,0),2,cv2.LINE_AA)

    cv2.imshow("Face Tracking And Counting ",frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()