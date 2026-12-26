# AI-Based Predictive Maintenance System

A Machine Learning project that predicts potential machine failures using operational data and presents predictions through an interactive Streamlit dashboard.

## Project Overview

This project uses the AI4I 2020 Predictive Maintenance Dataset to build a machine learning model that identifies potential machine failures based on operating conditions.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Matplotlib

## Features

- Machine failure prediction using a Random Forest model.
- Interactive dashboard built with Streamlit.
- Historical data visualizations.
- Feature importance analysis.
- Model evaluation using classification metrics and a confusion matrix.
- Downloadable prediction history.

## Dataset

AI4I 2020 Predictive Maintenance Dataset.

Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

## Project Structure

```text
AI-Based-Predictive-Maintenance-System/
├── app.py
├── train_model.py
├── requirements.txt
├── data/
├── models/
└── README.md
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/dhanashrinaradwar/AI-Based-Predictive-Maintenance-System.git
```

2. Open the project folder:

```bash
cd AI-Based-Predictive-Maintenance-System
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## Machine Learning Model

- Algorithm: Random Forest Classifier
- Dataset split: 80% training and 20% testing
- Class balancing: Balanced class weights
- Evaluation: Classification metrics and confusion matrix

## Author

Dhanashri Naradwar

GitHub: https://github.com/dhanashrinaradwar
