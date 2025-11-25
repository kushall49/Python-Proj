# Student Dropout Prediction System

A comprehensive system for predicting student dropout risk and analyzing factors contributing to academic success.

## Features

- Advanced feature engineering including age groups, parental education scores, and course intensity
- KNN-based imputation for handling missing values
- Multiple modeling approaches:
  - Linear Regression for risk scoring
  - Logistic Regression for classification
  - Decision Tree for comparison
- Interactive Streamlit dashboard with:
  - Data visualization
  - Risk level predictions
  - What-if analysis
- Fairness analysis across sensitive features
- Model evaluation using multiple metrics (Accuracy, F1, AUC)

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the Streamlit dashboard:
```bash
streamlit run app.py
```

2. The dashboard will open in your default web browser with three main tabs:
   - Data Overview: View dataset statistics and feature distributions
   - Predictions: Train models and view prediction results
   - What-If Analysis: Experiment with different feature values to see their impact on dropout risk

## Project Structure

- `feature_engineering.py`: Feature creation and transformation
- `preprocessing.py`: Data preprocessing with KNN imputation
- `modeling.py`: Model training and prediction
- `app.py`: Streamlit dashboard
- `requirements.txt`: Project dependencies

## Model Details

The system uses a combination of regression and classification approaches:

1. Linear Regression predicts a continuous risk score
2. The risk score is thresholded to classify students into risk levels (Low/Medium/High)
3. Additional classification models (Logistic Regression, Decision Tree) provide comparison

## Fairness Analysis

The system includes fairness metrics across sensitive features:
- Gender
- Scholarship status
- Other demographic factors

## Contributing

Feel free to submit issues and enhancement requests! 