# AI-Powered British Airways Customer Satisfaction Prediction System

Course Project — Build AI with AWS

---

# Overview

This project implements an AI-powered customer satisfaction prediction system for British Airways reviews using Natural Language Processing (NLP) and Machine Learning. The system analyzes passenger reviews, predicts customer satisfaction levels, identifies customer sentiment, detects complaint themes, and generates recommendation messages for service improvement.

The solution combines a trained machine learning model with a serverless AWS backend, exposing predictions through AWS Lambda and Amazon API Gateway. The architecture demonstrates how AI models can be deployed in a scalable cloud environment for real-time customer feedback analysis.

---

# Architecture

British Airways Customer Reviews Dataset

↓

Data Preprocessing & NLP

↓

TF-IDF Feature Engineering

↓

Machine Learning Model Training

↓

Trained Model Artifacts

↓

AWS Lambda (Prediction API)

↓

Amazon API Gateway

↓

Client Application / FastAPI / Streamlit Dashboard

---

# AWS Services Used

| Service | Purpose |
|----------|---------|
| Amazon S3 | Stores trained model artifacts and deployment resources |
| AWS Lambda | Serverless inference for customer satisfaction prediction |
| Amazon API Gateway | REST API endpoint for prediction requests |
| AWS IAM | Secure permissions for AWS resources |

---

# Dataset

**Dataset:** British Airways Customer Reviews

The dataset contains real customer reviews with service-related information including:

- Customer Review Text
- Review Title
- Rating
- Cabin Type
- Traveller Type
- Route
- Seat Comfort
- Food & Beverages
- Cabin Staff Service
- Value for Money

The objective is to predict overall customer satisfaction from textual reviews.

---

# Machine Learning Pipeline

The project performs:

- Text Cleaning
- Tokenization
- Stopword Removal
- TF-IDF Vectorization
- Sentiment Analysis using VADER
- Topic Modeling using LDA
- Customer Satisfaction Prediction
- Recommendation Generation

---

# Models Trained & Compared

| Model | Purpose |
|---------|---------|
| Logistic Regression | Baseline classification model |
| Random Forest | Ensemble learning comparison |
| Gradient Boosting | Improved prediction accuracy |
| XGBoost | High-performance boosting model |

The best-performing model was selected for deployment based on classification accuracy and overall evaluation metrics.

---

# Deployment Architecture

Instead of deploying the complete training pipeline, the trained model artifacts are separated from the preprocessing stage and loaded during inference.

The deployment architecture consists of:

- Trained Model
- TF-IDF Vectorizer
- Label Encoder
- AWS Lambda
- Amazon API Gateway

This lightweight deployment approach enables scalable serverless prediction without retraining the model.

---

# Customer Satisfaction Prediction API

The deployed Lambda function accepts customer reviews through API Gateway and returns:

- Predicted Satisfaction
- Prediction Confidence
- Sentiment
- Sentiment Score
- Recommendation Message

Example Response

```json
{
  "prediction": "Satisfied",
  "confidence": 0.95,
  "sentiment": "Positive",
  "recommendation": "Positive experience. Highlight as customer testimonial."
}
```

---

# Recommendation Engine

The system generates recommendation messages based on predicted satisfaction and detected customer themes.

Examples include:

- Positive experiences suitable for customer testimonials.
- Neutral reviews requiring trend monitoring.
- Dissatisfied reviews prioritized for customer follow-up.
- Theme-specific recommendations using topic modeling.

---

# Business Use Case

Airlines receive thousands of customer reviews every day, making manual analysis impractical.

This project enables airlines to:

- Automatically classify customer satisfaction
- Detect recurring customer complaints
- Prioritize dissatisfied customers
- Improve customer experience using AI-driven insights
- Support business decision-making through automated feedback analysis

---

# Repository Structure

```
british-airways-ai/
│
├── backend/
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── models/
│   ├── trained_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── label_encoder.pkl
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Model_Training.ipynb
│   └── 04_Topic_Modeling.ipynb
│
├── utils/
│
├── requirements.txt
│
└── README.md
```

---

# How to Run

## Clone Repository

```bash
git clone https://github.com/Simrannaroraa/british-airways-ai.git
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run FastAPI

```bash
uvicorn backend.main:app --reload
```

API Documentation:

```
http://localhost:8000/docs
```

## Run Streamlit Dashboard

```bash
streamlit run frontend/app.py
```

---

# AWS Deployment

The project demonstrates serverless deployment using:

- AWS Lambda
- Amazon API Gateway
- Amazon S3

The Lambda function exposes the prediction API, while API Gateway provides REST access for external applications.

---

# Future Enhancements

- Amazon Bedrock for AI-generated review summaries
- Amazon DynamoDB for prediction storage
- Real-time review streaming
- Multi-language sentiment analysis
- Dashboard analytics
- Customer feedback monitoring

---

# Conclusions

- Successfully built an end-to-end NLP pipeline for airline customer reviews.
- Developed multiple machine learning models for customer satisfaction prediction.
- Implemented sentiment analysis and topic modeling.
- Exposed the prediction model through AWS Lambda and Amazon API Gateway.
- Demonstrated a scalable serverless deployment architecture for AI-powered customer feedback analysis.