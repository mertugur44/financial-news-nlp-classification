# Financial News Classification with Natural Language Processing

This project compares **Natural Language Processing (NLP), Machine Learning, and Deep Learning** approaches for classifying financial news headlines as **positive, negative, or neutral**.

The study evaluates how different preprocessing and feature extraction techniques affect model performance, compares traditional machine learning algorithms with deep learning architectures, and analyzes an improved Artificial Neural Network (ANN) model.

## Dataset

The project uses the **Sentiment Analysis for Financial News** dataset published on Kaggle.

The dataset contains financial news headlines labeled with one of three sentiment classes:

- `positive`
- `negative`
- `neutral`

A total of **4,845 financial news records** were used in the modeling process.

📊 [`all-data.csv`](./all-data.csv) — Financial news dataset used in the project

## NLP and Data Preparation Pipeline

Before model training, the financial news headlines were processed through several preparation and feature engineering steps.

| Stage | Method |
| --- | --- |
| Text Cleaning | Removal of punctuation, numbers, and unnecessary characters |
| Normalization | Conversion of text to lowercase |
| Feature Extraction | TF-IDF |
| Feature Analysis | Variance Threshold |
| Dimensionality Reduction | PCA |
| Class Balancing | SMOTE |
| Model Evaluation | 5-Fold Stratified Cross-Validation |

The TF-IDF representation was limited to a maximum of **5,000 features**.

The effect of PCA on classification performance was also evaluated separately.

## Compared Models

### Machine Learning Models

| Model |
| --- |
| Naive Bayes |
| Support Vector Machine (SVM) |
| Logistic Regression |
| Random Forest |
| K-Nearest Neighbors (KNN) |

### Deep Learning Models

| Model |
| --- |
| Artificial Neural Network (ANN) |
| Long Short-Term Memory (LSTM) |
| Convolutional Neural Network (CNN) |
| Hierarchical Attention Network (HAN) |
| Transformer |

In addition, an improved ANN-based model was evaluated with different combinations of preprocessing, class balancing, and feature processing techniques.

## Best Result

The highest performance was achieved by the **improved ANN model without PCA**.

| Metric | Result |
| --- | ---: |
| Accuracy | **91.46%** |
| Precision | **91.54%** |
| Recall | **91.46%** |
| F1-Score | **91.37%** |
| Specificity | **96.95%** |
| AUC | **97.81%** |

When PCA was applied, accuracy decreased to **83.38%**.

This result indicates that, for this dataset, dimensionality reduction reduced computational complexity but also introduced information loss that negatively affected classification performance.

## Source Code

The Python source code is located under the [`src/`](./src) directory.

| File | Description |
| --- | --- |
| [`preprocessing.py`](./src/preprocessing.py) | Text preprocessing, TF-IDF, feature selection, PCA, and cross-validation preparation |
| [`machine_learning_models.py`](./src/machine_learning_models.py) | Naive Bayes, SVM, Logistic Regression, Random Forest, and KNN experiments |
| [`deep_learning_models.py`](./src/deep_learning_models.py) | ANN, LSTM, CNN, HAN, and Transformer experiments |
| [`custom_ann.py`](./src/custom_ann.py) | Improved ANN model, SMOTE, PCA comparison, and evaluation metrics |

For additional details about the experiment structure and source files:

📁 [`src/README.md`](./src/README.md)

## Project Files

| Resource | Description |
| --- | --- |
| [`all-data.csv`](./all-data.csv) | Financial news dataset |
| [`src/`](./src) | Python source code |
| [`requirements.txt`](./requirements.txt) | Python dependencies |
| [`FINANCIAL_NEWS_NLP_ARTICLE.pdf`](./FINANCIAL_NEWS_NLP_ARTICLE.pdf) | Academic article in Turkish |
| [`FINANCIAL_NEWS_NLP_ARTICLE_EN.pdf`](./FINANCIAL_NEWS_NLP_ARTICLE_EN.pdf) | Academic article in English |
| [`FINANCIAL_NEWS_NLP_RESULTS.pdf`](./FINANCIAL_NEWS_NLP_RESULTS.pdf) | Model comparisons, confusion matrices, PCA results, and experiment visualizations |

## Technologies and Methods

| Category | Technologies / Methods |
| --- | --- |
| Programming | Python |
| NLP & Feature Engineering | TF-IDF, text preprocessing |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Data Processing | Pandas, NumPy |
| Class Balancing | SMOTE |
| Dimensionality Reduction | PCA |
| Evaluation | Stratified K-Fold Cross-Validation |
| Neural Architectures | ANN, LSTM, CNN, HAN, Transformer |

## Installation

Install the required Python dependencies using:

```bash
pip install -r requirements.txt
```

The source code under `src/` is organized according to the different experiments performed during the study.

## Academic Articles

The methodology, literature review, experimental process, and detailed model results are documented in the academic articles.

🇹🇷 [View the Turkish Article](./FINANCIAL_NEWS_NLP_ARTICLE.pdf)

🇬🇧 [View the English Article](./FINANCIAL_NEWS_NLP_ARTICLE_EN.pdf)

## Results and Visualizations

Model comparisons, confusion matrices, PCA experiments, and additional result visualizations are available in a separate PDF document.

📈 [View Model Results and Visualizations](./FINANCIAL_NEWS_NLP_RESULTS.pdf)

## Authors

- Mert Uğur
- Sudenaz Özel
- Gülay Çiçek
