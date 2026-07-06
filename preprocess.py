from tensorflow.keras.preprocessing.text import Tokenizer
import pickle
import pandas as pd

# Dataset path
captions_path = "dataset/captions.txt"

# Read captions file
captions = pd.read_csv(captions_path)

# Show first 5 rows
print("First 5 rows:\n")
print(captions.head())

# Total number of captions
print("\nTotal Captions:", len(captions))

# Total columns
print("\nColumns:", captions.columns)

# First image
print("\nFirst Image:", captions.iloc[0]["image"])

# First Caption
print("First Caption:", captions.iloc[0]["caption"])


import string

# Function to clean captions
def clean_caption(caption):
    # Convert to lowercase
    caption = caption.lower()

    # Remove punctuation
    caption = caption.translate(str.maketrans('', '', string.punctuation))

    # Remove words with length <=1
    caption = " ".join([word for word in caption.split() if len(word) > 1])

    return caption

# Apply cleaning on all captions
captions["clean_caption"] = captions["caption"].apply(clean_caption)

print("\nFirst 5 Cleaned Captions:\n")
print(captions[["caption", "clean_caption"]].head()) 

# Add start and end tokens to the cleaned captions

captions["clean_caption"] = captions["clean_caption"].apply(
    lambda x: "startseq " + x + " endseq"
)

print("\nCaption with Tokens:\n")
print(captions["clean_caption"].head())

# Save the cleaned captions to a new CSV file

captions.to_csv("dataset/cleaned_captions.csv", index=False)

print("\nCleaned captions saved successfully!")

# Create tokenizer
tokenizer = Tokenizer()

# Fit tokenizer on cleaned captions
tokenizer.fit_on_texts(captions["clean_caption"])

print("\nTokenizer Created Successfully!")

# Vocabulary Size
vocab_size = len(tokenizer.word_index) + 1

print("\nVocabulary Size:", vocab_size)

# First 20 words in the vocabulary

print("\nFirst 20 Words in Vocabulary:\n")

for word, index in list(tokenizer.word_index.items())[:20]:
    print(word, ":", index)

    # Save tokenizer
with open("models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("\nTokenizer Saved Successfully!")

# Maximum Caption Length
max_length = max(
    len(caption.split())
    for caption in captions["clean_caption"]
)

print("\nMaximum Caption Length:", max_length)

