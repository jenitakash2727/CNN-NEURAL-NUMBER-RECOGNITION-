import numpy as np
import cv2
import pickle
import pyautogui

from keras.models import load_model
########### PARAMETERS ##############
width = 640
dist = 0
focal = 450
pixels = 30
height = 480
threshold = 0.65
cameraNo = 1



cap = cv2.VideoCapture(0)
cap.set(3,width)
cap.set(4,height)

model = load_model('model.h5')
Labels=["0","1","2","3"]
def preProcessing(img):
    img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    img = cv2.equalizeHist(img)
    img = img/255.0

    return img
while True:
    success, imgOrg = cap.read()
    img = np.asarray(imgOrg)
    print(img.shape)
    img = cv2.resize(img,(128,128))

    img = preProcessing(img)

    img = img.reshape(1, 128, 128,1)

    class_probabilities = model.predict(img)
    classIndex = int(np.argmax(class_probabilities))
    classIndex=Labels[classIndex]


    print("clsindex", classIndex)
    predictions = model.predict(img)
    print(predictions)
    probVal = np.amax(predictions)
    print("cls,prob", classIndex, probVal)

    if probVal > threshold:
        cv2.putText(imgOrg, str(classIndex) + "   " + str(probVal),
                    (50, 50), cv2.FONT_HERSHEY_COMPLEX,
                    1, (0, 0, 255), 1)



    cv2.imshow("Original Image", imgOrg)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break