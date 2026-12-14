import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np

# Load the dataset
# Make sure 'train.csv' is in the same directory as your script
df = pd.read_csv('train.csv')

# --- Feature Engineering and Preprocessing ---

# 1. Handle 'artists' column:
# We'll count the number of artists for each song as a new feature.
df['num_artists'] = df['artists'].astype(str).str.count(',') + 1

# 2. Handle 'release_date':
# Convert to datetime and extract the month. The year is already a feature.
# We will coerce errors, and then fill any NaNs that might result
df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
df['release_month'] = df['release_date'].dt.month
# Fill any missing month values with the mode (the most frequent month)
df.fillna({'release_month': df['release_month'].mode()[0]}, inplace=True)

# 3. Select features and target
# These are the columns the model will use to make predictions
features = [
    'acousticness', 'danceability', 'duration_ms', 'energy', 'explicit',
    'instrumentalness', 'key', 'liveness', 'loudness', 'mode',
    'speechiness', 'tempo', 'valence', 'year', 'num_artists', 'release_month'
]
target = 'popularity' # This is what we want to predict

X = df[features]
y = df[target]

# 4. One-hot encode categorical features
# This converts categorical columns like 'key' and 'mode' into a numerical format
X = pd.get_dummies(X, columns=['key', 'mode'], drop_first=True)

# --- Model Training ---

# 1. Split the data into training and testing sets
# 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Initialize and train the Random Forest Regressor model
# n_estimators=100 means the model is made of 100 "decision trees"
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# --- Evaluation ---

# 1. Make predictions on the test set
y_pred = model.predict(X_test)

# 2. Calculate and print evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: {mae}")
print(f"R-squared: {r2}")

# --- Feature Importance ---
# This shows us which features are most important for predicting popularity
feature_importances = pd.DataFrame(model.feature_importances_, index = X_train.columns, columns=['importance']).sort_values('importance', ascending=False)
print("\nFeature Importances:")
print(feature_importances)
