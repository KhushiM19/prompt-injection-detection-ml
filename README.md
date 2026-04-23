# Prompt Injection Detection using Supervised Learning

## Overview
This project detects instruction-override prompt injection attacks in Large Language Models using supervised machine learning.

## Features
- TF-IDF based feature extraction
- Models: Logistic Regression, Naive Bayes, SVM
- Real-time prompt classification
- High accuracy (~98%)

## Dataset
- 2000 prompts (safe + malicious)
- Balanced dataset

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib

## How to Run

1. Install dependencies:

```pip install -r requirements.txt```


2. Run the project:

```python main.py```


3. Test the system:
- Enter any prompt when asked
- Type `exit` to stop