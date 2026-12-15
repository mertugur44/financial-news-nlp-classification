# Financial News Classification with Natural Language Processing

This project evaluates **Natural Language Processing (NLP), Machine Learning, and Deep Learning** methods for classifying financial news headlines into positive, negative, and neutral sentiment categories.

The study compares traditional machine learning algorithms and deep learning architectures, examines the effects of text preprocessing and feature extraction techniques, and evaluates an improved Artificial Neural Network (ANN) model.

## Dataset

The project uses the **Sentiment Analysis for Financial News** dataset published on Kaggle.

| Property | Value |
| --- | --- |
| Total Records | 4,845 |
| Data Type | Financial news headlines |
| Classification Type | Multiclass sentiment classification |
| Sentiment Classes | Positive, Negative, Neutral |

[View the Financial News Dataset](./all-data.csv)

## NLP and Data Preparation Pipeline

Financial news headlines were processed through several preprocessing and feature engineering stages before model training.

| Stage | Method |
| --- | --- |
| Text Cleaning | Removal of punctuation, numbers, and unnecessary characters |
| Normalization | Lowercase conversion |
| Feature Extraction | TF-IDF |
| Feature Selection | Variance Threshold |
| Dimensionality Reduction | Principal Component Analysis (PCA) |
| Class Balancing | SMOTE |
| Model Evaluation | 5-Fold Stratified Cross-Validation |

The TF-IDF representation uses a maximum of **5,000 features**.

The effect of PCA on classification performance was evaluated through separate experiments.

## Compared Models

### Machine Learning

- Naive Bayes
- Support Vector Machine (SVM)
- Logistic Regression
- Random Forest
- K-Nearest Neighbors (KNN)

### Deep Learning

- Artificial Neural Network (ANN)
- Long Short-Term Memory (LSTM)
- Convolutional Neural Network (CNN)
- Hierarchical Attention Network (HAN)
- Transformer

An improved ANN model was also evaluated using different combinations of preprocessing, class balancing, and feature processing techniques.

## Model Results

The highest classification performance was achieved by the **improved ANN model without PCA**.

| Metric | Result |
| --- | ---: |
| Accuracy | **91.46%** |
| Precision | **91.54%** |
| Recall | **91.46%** |
| F1-Score | **91.37%** |
| Specificity | **96.95%** |
| AUC | **97.81%** |

### PCA Comparison

| Model Configuration | Accuracy |
| --- | ---: |
| Improved ANN without PCA | **91.46%** |
| Improved ANN with PCA | **83.38%** |

The experiments showed that PCA reduced dimensionality but also resulted in information loss that affected classification performance on this dataset.

## Technologies and Methods

| Area | Technologies / Methods |
| --- | --- |
| Programming | Python |
| Natural Language Processing | Text Preprocessing, TF-IDF |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Data Processing | Pandas, NumPy |
| Feature Selection | Variance Threshold |
| Class Balancing | SMOTE |
| Dimensionality Reduction | PCA |
| Model Evaluation | Stratified K-Fold Cross-Validation |
| Neural Architectures | ANN, LSTM, CNN, HAN, Transformer |

## Source Code

The Python implementation is organized under the [`src/`](./src) directory according to the experiments conducted in the study.

| File | Description |
| --- | --- |
| [`preprocessing.py`](./src/preprocessing.py) | Text preprocessing, TF-IDF, feature selection, PCA, and cross-validation preparation |
| [`machine_learning_models.py`](./src/machine_learning_models.py) | Naive Bayes, SVM, Logistic Regression, Random Forest, and KNN experiments |
| [`deep_learning_models.py`](./src/deep_learning_models.py) | ANN, LSTM, CNN, HAN, and Transformer experiments |
| [`custom_ann.py`](./src/custom_ann.py) | Improved ANN model, SMOTE, PCA comparison, and evaluation metrics |

Additional implementation details are available in the [source code documentation](./src/README.md).

## Installation

Clone the repository:

```bash
git clone https://github.com/mertugur44/financial-news-nlp-classification.git
cd financial-news-nlp-classification
```

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

The experiment implementations are located in the `src/` directory.

## Project Documentation

The academic articles document the literature review, research methodology, experimental process, and model evaluation results.

| Resource | Description |
| --- | --- |
| [Turkish Academic Article](./FINANCIAL_NEWS_NLP_ARTICLE.pdf) | Research methodology and findings in Turkish |
| [English Academic Article](./FINANCIAL_NEWS_NLP_ARTICLE_EN.pdf) | Research methodology and findings in English |
| [Model Results and Visualizations](./FINANCIAL_NEWS_NLP_RESULTS.pdf) | Model comparisons, confusion matrices, PCA experiments, and result visualizations |

## Authors

- Mert Uğur
- Sudenaz Özel
- Gülay Çiçek
