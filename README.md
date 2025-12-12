💖 Heart Disease Prediction App
This project implements a Heart Disease Prediction System using Machine Learning, specifically the Logistic Regression algorithm. The model is trained on a comprehensive dataset of clinical features to predict whether a patient is likely to have heart disease.

The core of this project is built using a Jupyter Notebook for data analysis and model training, which is then deployed as an interactive web application using Streamlit.

Features
Data Analysis: Loaded, cleaned, and explored a heart disease dataset (heart.csv).

Model Training: A Logistic Regression model was trained to perform binary classification (predicting 'disease' or 'no disease').

Model Evaluation: Performance metrics like Accuracy, Confusion Matrix, Precision, Recall, and F1 Score were calculated for both training and test sets.

Streamlit Deployment: The trained model is saved as a .pkl file and used within a Streamlit application to allow users to input patient data and receive a real-time prediction.

Predictive System: Includes a function to take user-defined input data, reshape it, and predict the heart disease status.

Metric,Training Data,Test Data
Accuracy Score,85.24%,80.48%
Precision,82.61%,76.86%
Recall,90.26%,88.57%
F1 Score,86.27%,82.30%

Confusion Matrix (Test Data)
The confusion matrix for the test set shows:

True Negative (TN): 72

False Positive (FP): 28

False Negative (FN): 12

True Positive (TP): 93

🔧 Technologies Used
Python: Programming language.

Pandas & NumPy: Data manipulation and numerical operations.

Scikit-learn: Machine learning library for Logistic Regression and evaluation metrics.

Matplotlib & Seaborn: Data visualization (e.g., Confusion Matrix heatmap).

Streamlit: For creating the interactive web application.

Joblib: To serialize and save the trained model (Heart Disease Predication.pkl).
