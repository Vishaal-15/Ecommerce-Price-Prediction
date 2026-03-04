# E-Commerce Best Time to Buy Recommendation System

## Overview
This project predicts the best time to purchase a product based on historical pricing data.  
It analyzes past price trends and applies machine learning forecasting to recommend the optimal time to buy.

The system combines:
- Historical price analysis
- Machine learning forecasting
- Backend API services

The goal is to help users make smarter purchasing decisions by identifying when product prices are expected to be lowest.

---

## Key Features

• Product price trend analysis  
• Rule-based recommendation using historical averages  
• Machine learning price forecasting  
• Backend API for product recommendation  
• Product catalog with images  
• User authentication and session management  

---

## Technologies Used

Frontend
- HTML
- CSS
- JavaScript

Backend
- Node.js
- Express.js

Database
- MongoDB

Machine Learning
- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM

Other Tools
- Joblib
- Flask API

---

## Project Structure
Price-Prediction
│
├── backend
│ ├── config
│ ├── middleware
│ ├── models
│ ├── images
│ └── server files
│
├── ML Scripts
│ ├── prepare_data.py
│ ├── rule_recommendation.py
│ ├── ml_forecast.py
│ └── api_recommend.py
│
├── dataset
│ └── product_price_data.csv
---

## Installation

### 1 Install Required Software

Make sure you have installed:

- Python 3.x
- Node.js
- MongoDB

---

## Step 1 – Install Python Dependencies

Run:


pip install pandas numpy scikit-learn flask lightgbm joblib


---

## Step 2 – Preprocess Dataset


python prepare_data.py


This step cleans and prepares the dataset for analysis.

---

## Step 3 – Generate Rule-Based Recommendations


python rule_recommendation.py


This method calculates recommendations using historical average prices.

---

## Step 4 – Train Machine Learning Model


python ml_forecast.py


This trains the LightGBM regression model to forecast future prices.

---

## Step 5 – Start Recommendation API


python api_recommend.py


The API will start on:


http://localhost:5000


---

## Step 6 – Query Recommendation

Example request:


http://localhost:5000/api/recommendation?product_id=101


The system will return the best time to buy the product.

---

## Method Comparison

| Method | Description |
|------|------|
| Rule-Based | Uses historical averages to suggest buying time |
| ML Forecast | Uses LightGBM to predict future price trends |

Machine learning performs better for larger datasets and complex price patterns.

---

## Real World Applications

• Smart shopping assistants  
• Price tracking platforms  
• E-commerce analytics systems  
• Consumer decision support tools  

---

## Author

Vishaal A K  
B.E Computer Science and Engineering  
Kumaraguru College of Technology
