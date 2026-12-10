# Dog–Cat Image Classification Using a CNN with Three Convolutional Layers

A beginner-friendly deep learning mini-project. A Convolutional Neural Network (CNN)
built **from scratch** (no pretrained models) with **exactly three `Conv2D` layers**
decides whether a picture shows a **Dog** or a **Cat**. A Streamlit web app lets
anyone upload an image and see the prediction and confidence.

## 1. Project structure

```
dog-cat-classification/
├── dataset/                      Kaggle images go here
├── models/
│   └── dog_cat_cnn_model.keras   created by train.py
├── notebooks/
│   └── model_training.ipynb      step-by-step version of the training
├── outputs/                      plots + metrics created by train.py
├── app.py                        Streamlit web app
├── train.py                      trains, evaluates and saves the model
├── predict.py                    shared preprocessing + prediction helpers
├── requirements.txt
└── README.md
```

How the files connect:

```
dataset/ --> train.py --> models/dog_cat_cnn_model.keras --> app.py (Streamlit UI)
                 |                                              ^
                 +--> outputs/ (plots, metrics) ----------------+
predict.py = shared helper used by train.py and app.py (same preprocessing everywhere)
```

## 2. CNN architecture

| # | Layer | Output shape |
|---|-------|--------------|
| 1 | Input | 128 × 128 × 3 |
| 2 | **Conv2D 1** (32 filters, 3×3, ReLU) | 126 × 126 × 32 |
| 3 | MaxPooling 2×2 | 63 × 63 × 32 |
| 4 | **Conv2D 2** (64 filters, 3×3, ReLU) | 61 × 61 × 64 |
| 5 | MaxPooling 2×2 | 30 × 30 × 64 |
| 6 | **Conv2D 3** (128 filters, 3×3, ReLU) | 28 × 28 × 128 |
| 7 | MaxPooling 2×2 | 14 × 14 × 128 |
| 8 | Flatten | 25,088 |
| 9 | Dense (128, ReLU) | 128 |
| 10 | Dropout (0.5) | 128 |
| 11 | Dense (1, Sigmoid) | 1  (0 = Cat, 1 = Dog) |

Optimizer: Adam · Loss: binary crossentropy · Total parameters ≈ 3.3 million.

## 3. Installation (Windows)

Use **Python 3.10, 3.11 or 3.12** (check with `python --version`). Open
**Command Prompt** or **PowerShell** in the project folder:

```bat
cd dog-cat-classification
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

(PowerShell: if `activate` is blocked, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.)

## 4. Get the dataset

1. Open <https://www.kaggle.com/c/dogs-vs-cats/data> (free Kaggle account needed;
   accept the competition rules) and download **train.zip**.
2. Extract it so the pictures are inside the `dataset` folder, for example
   `dataset\train\cat.0.jpg`, `dataset\train\dog.0.jpg`, ...

Any layout works as long as file names start with `cat` / `dog`, or the pictures
sit in folders named `cats` / `dogs`. Unlabelled images (like the Kaggle `test1`
folder) are ignored. The script splits the labelled images itself: **80% training,
20% testing**.

## 5. Train the model

```bat
python train.py                       :: 15 epochs (default)
python train.py --epochs 25           :: choose the number of epochs
python train.py --limit_per_class 2000   :: quick trial with 4000 images
```

Useful options: `--batch_size 32`, `--learning_rate 0.001`, `--data_dir path\to\images`.

Training on all 25,000 images on a normal laptop CPU takes roughly 10–20 minutes
per epoch for the first runs; use `--limit_per_class` to try things quickly.
If your PC runs out of memory, use `--limit_per_class 5000`.

When it finishes you will have:

* `models\dog_cat_cnn_model.keras` – the saved model
* `outputs\accuracy_plot.png`, `outputs\loss_plot.png` – training vs validation graphs
* `outputs\confusion_matrix.png`
* `outputs\metrics.json` – accuracy, precision, recall, F1-score
* `outputs\classification_report.txt`, `outputs\training_history.csv`

## 6. Run the web app

```bat
streamlit run app.py
```

The browser opens at <http://localhost:8501>. If the model has not been trained yet,
the app shows a message telling you to run `python train.py`.

App features: title and description, image upload (JPG/JPEG/PNG), image preview,
Dog/Cat prediction, confidence percentage, reset button, **About Project** tab and
**Model Architecture** tab. Invalid or corrupted files show a friendly error message.

## 7. Test one image from the command line

```bat
python predict.py path\to\image.jpg
```

## 8. Notebook version

```bat
jupyter notebook
```

Open `notebooks\model_training.ipynb` and run the cells from top to bottom. It does
the same work as `train.py`, split into small explained steps.

## 9. Notes for your report / viva

* **Normalization:** pixels are divided by 255 so values are between 0 and 1.
* **Data augmentation:** random flip, rotation, zoom and shift on training images only.
* **Why Dropout?** It randomly switches off 50% of the dense neurons during training
  to reduce overfitting.
* **Why sigmoid?** It outputs a probability between 0 and 1: ≥ 0.5 means Dog, otherwise Cat.
* **Validation = test split:** to keep the project simple, the 20% test split is
  also used as validation data during training, so the final metrics are on data the
  model never trained on, but it was also used to watch progress (no early stopping
  or tuning is done on it).
* **Limitation:** the model only knows Dog and Cat. A picture of a horse will still be
  labelled as one of them.

## 10. Troubleshooting

| Problem | Fix |
|---------|-----|
| `No cat/dog images found` | Check that the images are inside `dataset\` (see section 4). |
| `Trained model not found` | Run `python train.py` first. |
| `ModuleNotFoundError` | Activate the virtual environment and run `pip install -r requirements.txt`. |
| TensorFlow fails to install | Use 64-bit Python 3.10–3.12. |
| Out of memory while loading | Use `--limit_per_class 5000`. |
