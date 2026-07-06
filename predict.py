import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

from tensorflow.keras.models import Model


# -----------------------------
# Load trained model
# -----------------------------
model = load_model("models/final_model.keras")

print("Model Loaded Successfully")


# -----------------------------
# Load tokenizer
# -----------------------------
with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

print("Tokenizer Loaded")


# -----------------------------
# Maximum Caption Length
# -----------------------------
max_length = 34


# -----------------------------
# ResNet Feature Extractor
# -----------------------------
base_model = ResNet50(weights="imagenet")

feature_model = Model(
    inputs=base_model.inputs,
    outputs=base_model.layers[-2].output
)


def extract_feature(image_path):

    image = load_img(image_path, target_size=(224,224))

    image = img_to_array(image)

    image = np.expand_dims(image, axis=0)

    image = preprocess_input(image)

    feature = feature_model.predict(image, verbose=0)

    return feature


# -----------------------------
# Index -> Word
# -----------------------------
def idx_to_word(integer):

    for word, index in tokenizer.word_index.items():

        if index == integer:
            return word

    return None


# -----------------------------
# Generate Caption
# -----------------------------
def predict_caption(model, image):

    in_text = "startseq"

    for i in range(max_length):

        sequence = tokenizer.texts_to_sequences([in_text])[0]

        sequence = pad_sequences(
            [sequence],
            maxlen=max_length
        )

        yhat = model.predict(
            [image, sequence],
            verbose=0
        )

        yhat = np.argmax(yhat)

        word = idx_to_word(yhat)

        if word is None:
            break

        in_text += " " + word

        if word == "endseq":
            break

    return in_text


# -----------------------------
# Test Image
# -----------------------------
image_path = "dataset/Images/667626_18933d713e.jpg"

feature = extract_feature(image_path)

caption = predict_caption(model, feature)

caption = caption.replace("startseq", "")
caption = caption.replace("endseq", "")

print("\nGenerated Caption:")
print(caption.strip())