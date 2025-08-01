import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from keras.preprocessing.image import ImageDataGenerator
from keras.utils.np_utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from keras.layers import Dropout,Flatten
from keras.layers.convolutional import Conv2D,MaxPooling2D
import pickle

path = 'Data'
testRatio = 0.2
valRatio = 0.2
imageDimensions= (128,128,3)
batchSizeVal= 50
epochsVal = 10
stepsPerEpochVal = 2000




count = 0
images = []
classNo = []    #
myList = os.listdir(path)


print("Total Classes Detected:",len(myList))
noOfClasses = len(myList)
print("Importing Classes .......")


import os


for x in range (0,noOfClasses):# 0,4
    myPicList = os.listdir(path+"/"+str(x))
    print("mypiclist",myPicList)
    for y in myPicList:
        curImg = cv2.imread(path+"/"+str(x)+"/"+y)

        curImg = cv2.resize(curImg,(128,128))
        images.append(curImg)
        classNo.append(x)

    print(x,end= " ")
print(" ")
print("Total Images in Images List = ",len(images))
print("Total IDS in classNo List= ",len(classNo))



images = np.array(images)
classNo = np.array(classNo)
print(images.shape) #4064
print("clsno",classNo)

#### SPLITTING THE DATA

X_train,X_test,y_train,y_test = train_test_split(images,classNo,test_size=testRatio)
print("X_train",X_train.shape) #3521
print("X_test",X_test.shape)

X_train,X_validation,y_train,y_validation = train_test_split(X_train,y_train,test_size=valRatio) #same x train hlf hlf aa pirichum same athae mathiri ithuvum
print("xt",X_train)
print("yt",y_train.shape)
print(X_test.shape)
print(X_validation.shape)

numOfSamples= []
for x in range(0,noOfClasses):

    numOfSamples.append(len(np.where(y_train==x)[0]))
print("noofsample",numOfSamples)

plt.figure(figsize=(10,5))
plt.bar(range(0,noOfClasses),numOfSamples)
plt.title("No of Images for each Class")
plt.xlabel("Class ID")
plt.ylabel("Number of Images")
plt.show()

def preProcessing(img):

    img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    img = cv2.equalizeHist(img)
    img = img
    print("img",img)

    return img/255





X_train= np.array(list(map(preProcessing,X_train)))
print("prext",X_train.shape) #(2600,32,32)
X_test= np.array(list(map(preProcessing,X_test)))
X_validation= np.array(list(map(preProcessing,X_validation)))


#### RESHAPE IMAGES
X_train = X_train.reshape(X_train.shape[0],X_train.shape[1],X_train.shape[2],1)
print("X_train reshape",X_train.shape)
X_test = X_test.reshape(X_test.shape[0],X_test.shape[1],X_test.shape[2],1)
print("re x_test",X_test.shape)
X_validation = X_validation.reshape(X_validation.shape[0],X_validation.shape[1],X_validation.shape[2],1)


dataGen = ImageDataGenerator(width_shift_range=0.1,
                             height_shift_range=0.1,
                             zoom_range=0.2,
                             shear_range=0.1,
                             rotation_range=10)
dataGen.fit(X_train)
print("data",dataGen)


y_train = to_categorical(y_train,noOfClasses)
print("y_train cat",y_train)
y_test = to_categorical(y_test,noOfClasses)
print("cat ytest",y_test)
plt.imshow(X_test[1].reshape(128,128) ,cmap='gray')
plt.show()
print("ylabel",y_test[2])
print("cat y_train",y_train)
y_validation = to_categorical(y_validation,noOfClasses)

#### CREATING THE MODEL
def myModel():
    noOfFilters = 60
    sizeOfFilter1 = (5,5)
    sizeOfFilter2 = (3, 3)
    sizeOfPool = (2,2)
    noOfNodes= 1152

    model = Sequential()

    model.add((Conv2D(128,sizeOfFilter1,input_shape=(imageDimensions[0],
                      imageDimensions[1],1),activation='relu')))

    model.add(MaxPooling2D(pool_size=sizeOfPool))

    model.add((Conv2D(64,sizeOfFilter1,input_shape=(imageDimensions[0],
                      imageDimensions[1],1),activation='relu')))

    model.add(MaxPooling2D(pool_size=sizeOfPool))



    model.add((Conv2D(32, sizeOfFilter2, activation='relu')))#30

    model.add(MaxPooling2D(pool_size=sizeOfPool))

    model.add((Conv2D(16, sizeOfFilter2, activation='relu')))#30

    model.add(MaxPooling2D(pool_size=sizeOfPool))






    model.add(Flatten())
    model.add(Dense(noOfNodes,activation='relu'))

    model.add(Dense(noOfClasses, activation='softmax'))

    model.compile(Adam(lr=0.001),loss='categorical_crossentropy',metrics=['accuracy'])
    # print("mp",model.predict())
    return model

model = myModel()
print(model.summary())


history = model.fit_generator(dataGen.flow(X_train,y_train,
                                 batch_size=batchSizeVal),

                                 epochs=epochsVal,
                                 validation_data=(X_validation,y_validation),
                                 shuffle=1)

#### PLOT THE RESULTS
plt.figure(1)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.legend(['training','validation'])
plt.title('Loss')
plt.xlabel('epoch')
plt.figure(2)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.legend(['training','validation'])
plt.title('Accuracy')
plt.xlabel('epoch')
plt.show()


score = model.evaluate(X_test,y_test,verbose=0)
print('Test Score = ',score[0])
print('Test Accuracy =', score[1])


model.save("num.h5")
print(model.input_shape)