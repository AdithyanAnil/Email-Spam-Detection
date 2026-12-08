# 📧 Email Spam Detection Using Naive Bayes

## 📌 Project Overview

Email Spam Detection is a Machine Learning project that classifies email messages into two categories: **Spam** and **Ham (Not Spam)**.

The project uses the **Naive Bayes classification algorithm** along with Natural Language Processing (NLP) techniques to analyze email content and predict whether a message is spam.

An interactive web application is developed using Streamlit, allowing users to enter email messages and get instant classification results.

## 🚀 Features

- Spam and Ham email classification.
- Naive Bayes Machine Learning algorithm.
- NLP-based text processing.
- Automated email message prediction.
- Interactive Streamlit web interface.
- Model evaluation and performance metrics.
- Fast and simple predictions.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Natural Language Processing (NLP)
- Naive Bayes
- Streamlit
- Pickle

## 📂 Project Structure

```text
Email Spam Detection/
│
├── dataset/
│   └── email_spam.csv
│
├── env/
│
├── .gitignore
├── app.py
├── metrics.json
├── model.py
├── preprocessing.py
├── requirements.txt
└── spam_model.pkl
```

## 🧠 Machine Learning Workflow

1. **Dataset Loading:** Load the email dataset.
2. **Text Preprocessing:** Clean and prepare email messages.
3. **Feature Extraction:** Convert text into numerical features.
4. **Model Training:** Train the Naive Bayes classifier.
5. **Model Evaluation:** Evaluate performance using classification metrics.
6. **Model Serialization:** Save the trained model using Pickle.
7. **Prediction:** Classify new email messages as Spam or Ham.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/AdithyanAnil/Email-Spam-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd "Email Spam Detection"
```

### 3. Create a Virtual Environment

```bash
python -m venv env
```

### 4. Activate the Environment

Windows CMD:

```bash
env\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

## 📊 Model Evaluation

The model performance is evaluated using classification metrics such as:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

These metrics help evaluate the model's ability to identify spam messages while minimizing incorrect classifications.

## 🎯 Learning Outcomes

- Understanding supervised Machine Learning.
- Implementing the Naive Bayes algorithm.
- Applying NLP for text classification.
- Understanding model training and prediction.
- Using Pickle for model serialization.
- Building ML applications using Streamlit.
- Evaluating classification performance.

