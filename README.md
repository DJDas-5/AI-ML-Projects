# AI & Machine Learning Assignments

A collection of six AI/ML laboratory assignments covering supervised learning, deep learning, computer vision, natural language processing, and model deployment.

## Assignments

| No. | Topic | Format |
|---:|---|---|
| 01 | [Diabetes Prediction using a Multilayer Perceptron (MLP)](./01-Diabetes-Prediction-MLP/) | Jupyter Notebook |
| 02 | [NYC Taxi Fare Prediction using a Deep Feedforward Neural Network](./02-NYC-Taxi-Fare-Prediction/) | Jupyter Notebook |
| 03 | [Cats vs Dogs Image Classification using CNN Transfer Learning](./03-Cats-vs-Dogs-CNN-Transfer-Learning/) | Jupyter Notebook |
| 04 | [Image Denoising using Autoencoders](./04-Image-Denoising-Autoencoders/) | Jupyter Notebook |
| 05 | [IMDb Movie Review Sentiment Classification using RNNs](./05-IMDb-Sentiment-Classification-RNN/) | Jupyter Notebook |
| 06 | [Siamese Neural Network Face Recognition](./06-Siamese-Neural-Network-Face-Recognition/) | Python application + trained embedding model |

## Repository structure

```text
AI-ML-Assignments/
├── 01-Diabetes-Prediction-MLP/
├── 02-NYC-Taxi-Fare-Prediction/
├── 03-Cats-vs-Dogs-CNN-Transfer-Learning/
├── 04-Image-Denoising-Autoencoders/
├── 05-IMDb-Sentiment-Classification-RNN/
└── 06-Siamese-Neural-Network-Face-Recognition/
```

## Getting started

- Open each `.ipynb` file using **Google Colab**, Jupyter Notebook, or JupyterLab.
- Read the assignment-specific `README.md` and the setup instructions at the beginning of each notebook.
- Install the libraries required by that assignment. Requirements differ between notebooks, so there is intentionally no single global `requirements.txt`.
- Download datasets separately where the notebook or project README instructs you to do so. Dataset files are not included by default.

## Assignment 06: Face Recognition

The face-recognition project uses a Siamese Neural Network and includes Python modules, a Streamlit interface, test cases, example training outputs, and a trained embedding model. Follow its own README for Python-version, dataset, setup, training, and run instructions. The local registered-user database and the generated cropped face image are intentionally excluded; the application creates its local database when first run.

## Important notes

- The notebooks are retained as uploaded; the assignment code and cells have not been rewritten.
- Notebook outputs are retained where they were part of the uploaded notebooks.
- Large datasets and user-specific runtime data should not be committed to this repository.
- Review dataset licences and model/data usage terms before redistributing datasets or generated artifacts. 
