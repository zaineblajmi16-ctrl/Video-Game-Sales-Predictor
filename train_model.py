import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib

df = pd.read_csv("data/processed/cleaned_vgsales.csv")

X = df.drop('Global_Sales', axis=1) 
y = df['Global_Sales']

X = X.select_dtypes(exclude=['object'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [None, 10, 20],
    'min_samples_split': [5, 10]
}

print("Running Grid Search... Go grab a coffee, this might take a few minutes!")

base_model = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(estimator=base_model, param_grid=param_grid, 
                           cv=3, scoring='neg_mean_absolute_error', n_jobs=-1)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

print(f"Optimal Parameters: {grid_search.best_params_}")

predictions = best_model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"Optimized Model MAE: {mae:,.2f} million copies")

joblib.dump(best_model, 'model/optimized_vgsales_model.pkl')
joblib.dump(list(X.columns), 'model/model_columns.pkl')
print("Model and columns saved successfully!")