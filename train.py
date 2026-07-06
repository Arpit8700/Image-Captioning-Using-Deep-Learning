import pickle
import numpy as np
import pandas as pd

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM
from tensorflow.keras.layers import Embedding, Dropout, add

# Load cleaned captions
captions = pd.read_csv("dataset/cleaned_captions.csv")

print("Captions Loaded Successfully")
print(captions.head())

# Load extracted image features
with open("models/features.pkl", "rb") as f:
    features = pickle.load(f)

print("Features Loaded Successfully")
print("Total Features:", len(features))

# Load tokenizer
with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

print("Tokenizer Loaded Successfully")

# Vocabulary Size
vocab_size = len(tokenizer.word_index) + 1

print("Vocabulary Size:", vocab_size)

# Maximum Caption Length
max_length = max(
    captions["clean_caption"].apply(lambda x: len(x.split()))
)

print("Maximum Caption Length:", max_length)

# Create Image -> Captions Mapping

mapping = {}

for _, row in captions.iterrows():

    image = row["image"]
    caption = row["clean_caption"]

    if image not in mapping:
        mapping[image] = []

    mapping[image].append(caption)

print("\nTotal Images in Mapping:", len(mapping))

# Show First Image
first_image = list(mapping.keys())[0]

print("\nFirst Image:")
print(first_image)

print("\nCaptions of First Image:\n")

for cap in mapping[first_image]:
    print(cap)

def data_generator(data_keys,
                   mapping,
                   features,
                   tokenizer,
                   max_length,
                   vocab_size,
                   batch_size):

    X1, X2, y = list(), list(), list()

    n = 0

    while True:

        for key in data_keys:

            captions = mapping[key]

            for caption in captions:

                seq = tokenizer.texts_to_sequences([caption])[0]

                for i in range(1, len(seq)):

                    in_seq, out_seq = seq[:i], seq[i]

                    in_seq = pad_sequences(
                        [in_seq],
                        maxlen=max_length
                    )[0]

                    out_seq = to_categorical(
                        out_seq,
                        num_classes=vocab_size
                    )

                    X1.append(features[key][0])
                    X2.append(in_seq)
                    y.append(out_seq)

            n += 1

            if n == batch_size:

                yield (
                    (
                        np.array(X1, dtype=np.float32),
                        np.array(X2, dtype=np.int32),
                    ),
                    np.array(y, dtype=np.float32)
                )

                X1, X2, y = [], [], []
                n = 0

# ===========================
# Image Feature Extractor
# ===========================

inputs1 = Input(shape=(2048,))
fe1 = Dropout(0.4)(inputs1)
fe2 = Dense(256, activation="relu")(fe1)

# ===========================
# Caption Sequence Model
# ===========================

inputs2 = Input(shape=(max_length,))
se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
se2 = Dropout(0.4)(se1)
se3 = LSTM(256)(se2)

# ===========================
# Decoder Model
# ===========================

decoder1 = add([fe2, se3])
decoder2 = Dense(256, activation="relu")(decoder1)
outputs = Dense(vocab_size, activation="softmax")(decoder2)

# Final Model

model = Model(inputs=[inputs1, inputs2], outputs=outputs)

print("Model Created Successfully")

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam"
)

print("Model Compiled Successfully")

# Split Data

image_ids = list(mapping.keys())

split = int(len(image_ids) * 0.90)

train = image_ids[:split]
test = image_ids[split:]

print("Training Images:", len(train))
print("Testing Images:", len(test))

batch_size = 8
train_generator = data_generator(
    train,
    mapping,
    features,
    tokenizer,
    max_length,
    vocab_size,
    batch_size
)

print("Training Generator Ready")

steps = len(train) // batch_size

print("Steps Per Epoch:", steps)

epochs = 20

for i in range(epochs):

    print(f"\nEpoch {i+1}/{epochs}")

    model.fit(
        train_generator,
        epochs=1,
        steps_per_epoch=steps,
        verbose=1
    )

    model.save(f"models/model_epoch_{i+1}.keras")

    print(f"Model Saved : model_epoch_{i+1}.keras")

    model.save("models/final_model.keras")

print("Final Model Saved Successfully!")
