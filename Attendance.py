import cv2
import numpy as np
import face_recognition
import os

from _dlib_pybind11.image_dataset_metadata import images

path = 'images'

myList = os.listdir(path)
image = []
classnames = []

for i in myList:
    image.append(cv2.imread(f'{path}/{i}'))
    classnames.append(os.path.splitext(i)[0])
print(classnames)

def encoding(images):
    encodeList = []
    for imag in images:
        imag = cv2.cvtColor(imag, cv2.COLOR_BGR2RGB)
        enco = face_recognition.face_encodings(imag)[0]
        encodeList.append(enco)
    return encodeList

encodedList = encoding(image)

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    imgS = cv2.resize(img, (0,0),None,0.25,0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurr = face_recognition.face_locations(imgS)
    encodeCurr = face_recognition.face_encodings(imgS,facesCurr)

    for encodeFace,faceLoc in zip(encodeCurr, facesCurr):
        matches = face_recognition.compare_faces(encodedList,encodeFace)
        faceDis = face_recognition.face_distance(encodedList,encodeFace)

        matchIndex = np.argmin(faceDis)
        if matches[matchIndex]:
            name = classnames[matchIndex].upper()

            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
            cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.rectangle(img,(x1,y2-35),(x2,y2),(0,255,0),cv2.FILLED)
            cv2.putText(img,name,(x1+6,y2-6),cv2.FONT_HERSHEY_PLAIN,1,(255,255,255),2)
        else:
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 0, 255), cv2.FILLED)
            cv2.putText(img, 'Unauthorized', (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 2)

    cv2.imshow('Picture', img)
    cv2.waitKey(1)


