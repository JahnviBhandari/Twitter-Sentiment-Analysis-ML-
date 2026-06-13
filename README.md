# Twitter Sentiment Analysis using Machine Learning

A Machine Learning based Twitter Sentiment Analysis application built using Python, Scikit-Learn, TF-IDF, Logistic Regression, SQLite, and Streamlit.

## Features

* Sentiment Prediction
* TF-IDF Vectorization
* Logistic Regression Classifier
* Confidence Score
* SQLite Database Storage
* Analytics Dashboard
* Prediction History
* CSV Export
* Interactive Streamlit UI

## Machine Learning Pipeline

Dataset → Text Cleaning → TF-IDF → Logistic Regression → Prediction

## Dataset

Sentiment140 Dataset

* 1.6 Million Tweets
* Binary Sentiment Classification
* Positive and Negative Labels

## Technologies Used

* Python
* Pandas
* Scikit-Learn
* Streamlit
* SQLite
* Matplotlib

## Project Structure

TwitterSentimentML

├── data

├── database

├── models

├── services

├── ui

├── train_model.py

├── requirements.txt

└── README.md

## Installation

pip install -r requirements.txt

## Run

streamlit run ui/app.py

## Model Performance

* Algorithm: Logistic Regression
* Feature Extraction: TF-IDF
* Accuracy: ~79%
