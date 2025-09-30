import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.preprocessing import image
import numpy as np

dataset=image_dataset_from_directory("MRI SCANS",image_size=(150,150),batch_size=32,shuffle=True,seed=123)

data_augmentation=tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])

normalization_layer=layers.Rescaling(1./255)

model=models.Sequential([
    data_augmentation,
    normalization_layer,
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(150,105)+(3,)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128,(3,3),activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128,activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(4,activation='softmax')

])

model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])

model.fit(dataset,epochs=15)
model.save("barin_mri_cnn.h5")