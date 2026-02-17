import cv2
import numpy as np
import face_recognition

imghrithik = face_recognition.load_image_file("images/hrithik.jpg")
imghrithik = cv2.cvtColor(imghrithik, cv2.COLOR_BGR2RGB)
imgTest = face_recognition.load_image_file("images/elon_musk_royal_society.jpg")
imgTest = cv2.cvtColor(imgTest, cv2.COLOR_BGR2RGB)


faceLoc = face_recognition.face_locations(imghrithik)[0]

encodeHri = face_recognition.face_encodings(imghrithik)[0]
cv2.rectangle(imghrithik, (faceLoc[3],faceLoc[0]), (faceLoc[1],faceLoc[2]), (0, 255, 0), 2)

faceLocTest = face_recognition.face_locations(imgTest)[0]
encodeHri_test = face_recognition.face_encodings(imgTest)[0]
cv2.rectangle(imgTest, (faceLocTest[3],faceLocTest[0]), (faceLocTest[1],faceLocTest[2]), (0, 255, 0), 2)

results = face_recognition.compare_faces([encodeHri_test], encodeHri)
if (results[0]):
    print("They are the same person")
else:
    print("They are not the same")

dist = face_recognition.face_distance([encodeHri_test], encodeHri)
cv2.putText(imgTest,f'{results}, {np.round(dist[0],2)}',(50,50),cv2.QT_FONT_NORMAL,2,(0,0,255),2)

cv2.imshow("Hrithik", imghrithik)
cv2.imshow("Hrithik test", imgTest)

cv2.waitKey(0)