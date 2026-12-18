# Fashion Product Image Classification System

A deep learning project that classifies images of clothing and fashion accessories into **10 categories** using a **Convolutional Neural Network (CNN)**, with an interactive **Streamlit** web application.

**Student:** SHETH ARYAN
**Enrollment No.:** 2502030430076
**University:** Silver Oak University
**Topic:** DL - Image Classification System

---

## Project Overview

Online shopping websites list thousands of products, and each one must be placed in the correct category. This project automates that task: given a picture of a clothing item, the model predicts its category and shows a confidence score for every class.

## Objectives

- Build a CNN that classifies fashion product images into 10 classes.
- Evaluate the model using accuracy, precision, recall, F1-score and a confusion matrix.
- Provide a simple web interface to upload an image or inspect test images and see predictions.

## Classes

T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

## Dataset

A 6,000-image subset of **Fashion-MNIST** (Zalando Research), stored in `dataset.csv`.

| Property | Value |
|---|---|
| Total images | 6,000 (600 per class) |
| Image size | 28 x 28 pixels, grayscale (784 pixel columns + 1 label column) |
| Train / test split | 80% / 20% (4,800 / 1,200 images), stratified |

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Reading the CSV dataset and building result tables |
| NumPy | Handling and scaling image pixel arrays |
| Scikit-learn | Train/test split, confusion matrix, classification report |
| TensorFlow / Keras | Building and training the CNN |
| Streamlit | Web user interface |
| IBM Bob | Development environment |

## Model Architecture

| Layer | Details |
|---|---|
| Conv2D | 32 filters, 3x3, ReLU |
| MaxPooling2D | 2x2 |
| Conv2D | 64 filters, 3x3, ReLU |
| MaxPooling2D | 2x2 |
| Flatten | - |
| Dense | 128 units, ReLU |
| Dropout | 30% |
| Dense (output) | 10 units, Softmax |

**Training settings:** Adam optimizer, sparse categorical cross-entropy loss, 10 epochs, batch size 64, 10% validation split, random seed 42.

## Results

- **Test accuracy: 86.1%** (1,033 of 1,200 unseen test images classified correctly)
- **Best classes (F1-score):** Bag 0.98, Ankle boot 0.96, Sandal 0.95, Trouser 0.94, Sneaker 0.92
- **Weakest classes (F1-score):** Shirt 0.56, Coat 0.77 - these look similar to T-shirt/top and Pullover at 28 x 28 resolution.

## Application Features

1. **Upload image** - upload a PNG/JPG and get the predicted class with probabilities.
2. **Try a test image** - view any test-set image with its actual and predicted class.
3. **Model results** - accuracy, training/validation graph, classification report and confusion matrix.

## Project Files

| File | Description |
|---|---|
| `app.py` | Complete Python source code (model + Streamlit app) |
| `dataset.csv` | Dataset used in the project |
| `requirements.txt` | Python libraries required |
| `Project_Report.pdf` | Project report with overview and UI/output screenshots |

## How to Run

1. Install **Python 3.13** (TensorFlow does not yet support Python 3.14).
2. Download or clone this repository and open a terminal in the project folder.
3. Create a virtual environment and install the libraries:

```bash
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

4. Start the application:

```bash
.venv\Scripts\python.exe -m streamlit run app.py
```

5. Open `http://localhost:8501` in your browser. The model trains on first load (about a minute).

(On macOS/Linux use `python3.13 -m venv .venv`, then `.venv/bin/python`.)

## Limitations

- The model was trained on small grayscale product images, so **real photographs** with different lighting or backgrounds may be classified with low confidence.
- Only a 6,000-image subset was used; the full 70,000-image dataset would likely improve accuracy.
- The system can only choose among the 10 trained classes.

## Future Scope

- Train on the full dataset and add data augmentation.
- Use transfer learning (for example MobileNet) for better results on real photos.
- Add more categories and colour images, and deploy the app online.

## Acknowledgements

Dataset: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research (MIT License).
