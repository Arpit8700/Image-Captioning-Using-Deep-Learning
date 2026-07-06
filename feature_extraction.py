import os
import pickle
import numpy as np

from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array

from tensorflow.keras.models import Model

# Image Folder
IMAGE_PATH = "dataset/Images"

# Load Pretrained ResNet50
model = ResNet50(weights="imagenet")

# Remove last classification layer
model = Model(inputs=model.inputs,
              outputs=model.layers[-2].output)

print("ResNet50 Loaded Successfully")

def extract_feature(img_path):

    image = load_img(img_path, target_size=(224,224))

    image = img_to_array(image)

    image = np.expand_dims(image, axis=0)

    image = preprocess_input(image)

    feature = model.predict(image, verbose=0)

    return feature

features = {}

images = os.listdir(IMAGE_PATH)

print("Total Images :", len(images)) 

for i, image_name in enumerate(images):

    img_path = os.path.join(IMAGE_PATH, image_name)

    feature = extract_feature(img_path)

    features[image_name] = feature

    if (i+1) % 500 == 0:
        print(f"{i+1} Images Completed")

pickle.dump(features,
            open("models/features.pkl","wb"))

print("Features Saved Successfully")        