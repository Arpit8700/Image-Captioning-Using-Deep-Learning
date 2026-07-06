# Image Captioning using Deep Learning

## Overview
This project generates captions for images using Deep Learning.

## Technologies Used
- Python
- TensorFlow / Keras
- ResNet50
- LSTM
- NumPy
- Pandas

## Project Structure

Image Captioning/
│
├── dataset/
├── models/
│ ├── final_model.keras
│ ├── tokenizer.pkl
│ └── features.pkl
├── feature_extraction.py
├── preprocess.py
├── train.py
├── predict.py
├── requirements.txt
└── README.md

## How to Run

### Install requirements

```bash
pip install -r requirements.txt
```

### Extract Features

```bash
python feature_extraction.py
```

### Preprocess

```bash
python preprocess.py
```

### Train Model

```bash
python train.py
```

### Predict

```bash
python predict.py
```

## Sample Output

```
Generated Caption:
three children sit on deck taking picture of soda cans
```

## Author

Name : Arpit Patel

COURSE : Bachelor of Technology (B.Tech)

Branch : Computer Science Engineering