# AI & Machine Learning Projects

A collection of six AI and machine-learning lab assignments covering supervised learning, neural networks, computer vision, natural language processing, and face recognition.

## Table of contents

- [Projects at a glance](#projects-at-a-glance)
- [Technologies](#technologies)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Datasets and privacy](#datasets-and-privacy)
- [Notes](#notes)

## Projects at a glance

| No. | Project | Main topics | Notebook / entry point |
|---:|---|---|---|
| 01 | [Diabetes Prediction using MLP](./01-Diabetes-Prediction-MLP/) | EDA, preprocessing, classification baselines, MLP, hyperparameter tuning, evaluation | [Open notebook](./01-Diabetes-Prediction-MLP/diabetes-prediction-mlp.ipynb) |
| 02 | [NYC Taxi Fare Prediction](./02-NYC-Taxi-Fare-Prediction/) | Regression, geospatial and time features, feature scaling, feedforward neural networks, Optuna tuning | [Open notebook](./02-NYC-Taxi-Fare-Prediction/nyc-taxi-fare-prediction.ipynb) |
| 03 | [Cats vs Dogs Image Classification](./03-Cats-vs-Dogs-CNN-Transfer-Learning/) | CNNs, transfer learning, augmentation, fine-tuning, model comparison | [Open notebook](./03-Cats-vs-Dogs-CNN-Transfer-Learning/cats-vs-dogs-transfer-learning.ipynb) |
| 04 | [Image Denoising with Autoencoders](./04-Image-Denoising-Autoencoders/) | Image preprocessing, noisy-image reconstruction, autoencoder architectures | [Open notebook](./04-Image-Denoising-Autoencoders/image-denoising-autoencoders.ipynb) |
| 05 | [IMDb Movie Review Sentiment Classification](./05-IMDb-Sentiment-Classification-RNN/) | Text preprocessing, sequence padding, RNNs, sentiment prediction, evaluation | [Open notebook](./05-IMDb-Sentiment-Classification-RNN/imdb-sentiment-classification-rnn.ipynb) |
| 06 | [Face Recognition with a Siamese Neural Network](./06-Siamese-Neural-Network-Face-Recognition/) | Face detection, embeddings, similarity distance, threshold-based recognition, Streamlit application | [Project instructions](./06-Siamese-Neural-Network-Face-Recognition/README.md) |

Each project folder contains its own README with assignment-specific details and instructions.

## Technologies

The projects use different tools depending on the task. The lists below summarize the libraries referenced in the notebooks and the face-recognition project's requirements.

| Project | Main technologies and libraries |
|---|---|
| 01 — Diabetes Prediction | Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, TensorFlow/Keras, Keras Tuner, KaggleHub, Gradio |
| 02 — NYC Taxi Fare Prediction | Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, TensorFlow/Keras, Optuna, Gradio, Streamlit |
| 03 — Cats vs Dogs | Python, NumPy, Pandas, Matplotlib, Pillow, TensorFlow/Keras, Scikit-learn, KaggleHub, Streamlit |
| 04 — Image Denoising | Python, NumPy, Pandas, Matplotlib, Seaborn, TensorFlow/Keras, scikit-image |
| 05 — IMDb Sentiment | Python, NumPy, Pandas, Matplotlib, Seaborn, TensorFlow/Keras, Scikit-learn, Gradio, Joblib |
| 06 — Face Recognition | Python, TensorFlow, NumPy, OpenCV, Pillow, Streamlit |

## Repository structure

```text
AI-ML-Projects/
├── 01-Diabetes-Prediction-MLP/
│   ├── README.md
│   └── diabetes-prediction-mlp.ipynb
├── 02-NYC-Taxi-Fare-Prediction/
│   ├── README.md
│   └── nyc-taxi-fare-prediction.ipynb
├── 03-Cats-vs-Dogs-CNN-Transfer-Learning/
│   ├── README.md
│   └── cats-vs-dogs-transfer-learning.ipynb
├── 04-Image-Denoising-Autoencoders/
│   ├── README.md
│   └── image-denoising-autoencoders.ipynb
├── 05-IMDb-Sentiment-Classification-RNN/
│   ├── README.md
│   └── imdb-sentiment-classification-rnn.ipynb
└── 06-Siamese-Neural-Network-Face-Recognition/
    ├── README.md
    ├── requirements.txt
    ├── Python source files
    ├── models/
    ├── outputs/
    └── test_cases/
```

## Getting started

### Jupyter Notebook assignments (01–05)

1. Open the required project folder.
2. Read that folder's README and the setup cells near the beginning of its notebook.
3. Open the notebook in [Google Colab](https://colab.research.google.com/), Jupyter Notebook, or JupyterLab.
4. Install the libraries required by that specific assignment.
5. Download or configure the dataset as directed by the notebook, then run the cells in order.

There is no single root-level `requirements.txt`: the notebooks have different dependencies and runtime requirements.

### Face-recognition project (06)

Follow the dedicated [Face Recognition README](./06-Siamese-Neural-Network-Face-Recognition/README.md) for the supported Python environment, dependency installation, dataset setup, training, testing, and application launch instructions.

## Datasets and privacy

- Dataset files are not included by default. Follow the instructions in each project to obtain the required dataset.
- Check each dataset's licence and terms before using or redistributing it.
- Do not commit private images, face crops, registered-user records, credentials, API keys, or other personal data.
- The face-recognition project keeps its local registered-user database out of the repository. The application creates local runtime data when used.

## Notes

- The five notebook assignments are provided as Jupyter notebooks. The sixth assignment is a Python face-recognition application rather than a notebook.
- The notebooks and their cells were retained from the supplied assignment files; this repository README describes their contents but does not claim independent validation of every result.
- Check each project README for its own setup and execution details. 
