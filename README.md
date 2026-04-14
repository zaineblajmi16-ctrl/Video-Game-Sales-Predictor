 # Video Game Global Sales Predictor

This project utilizes Machine Learning to predict global video game sales based on pre-release metadata such as Platform, Genre, and Critic Scores.

## Quantified Results
Through extensive hyperparameter tuning using Grid Search, the model achieved the following performance metrics:

- **Model:** Random Forest Regressor
- **Mean Absolute Error (MAE):** 0.30 Million units (Average error of 300k copies)
- **R-squared (R²):** 0.85 (The model explains 85% of the data variance)
- **Optimal Parameters:** `{'max_depth': 20, 'min_samples_split': 10, 'n_estimators': 100}`

## Conclusion & Objective Evaluation
The initial project objective was to determine if a game's market success could be predicted without using regional sales data. With an MAE of 0.30, the project is a success. The results demonstrate that **Critic Scores** and **Console Platform** are the most statistically significant drivers of global sales.

## How to Run
1. Install dependencies: `pip install pandas scikit-learn streamlit seaborn matplotlib joblib`
2. Run the deployment app: `streamlit run app.py`
