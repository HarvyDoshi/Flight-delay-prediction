import pandas as pd
import lightgbm as lgb
import pickle
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# 1. Load the expanded dataset
# Ensure you have generated 'flight_data_v2.csv' before running this
data_path = 'flight_data_v2.csv'

if not os.path.exists(data_path):
    print(f"Error: {data_path} not found. Please run your data generation script first.")
    exit()

df = pd.read_csv(data_path)

# 2. Preprocessing: Fit and store encoders
# We save the encoders so the GUI can use the exact same numerical mapping
encoders = {}
categorical_cols = ['Airline', 'Source', 'Destination', 'Weather', 'TrafficLevel']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# 3. Define Features (X) and Target (y)
# Features: Airline, Source, Destination, Month, DayOfWeek, Hour, Distance, Weather, WindSpeed, Visibility, TrafficLevel
X = df.drop('Delayed', axis=1)
y = df['Delayed']

# Split for training and validation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train LightGBM Model
# This model is optimized for tabular data and handles categorical inputs efficiently
model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42
)

print("Starting training...")
model.fit(
    X_train, 
    y_train, 
    eval_set=[(X_test, y_test)], 
    eval_metric='binary_logloss'
)

# 5. Save the Model and Encoders together
# Saving as a dictionary solves the 'name encoders is not defined' error
os.makedirs("model", exist_ok=True)
model_package = {
    "model": model,
    "encoders": encoders,
    "feature_names": X.columns.tolist()
}

with open(os.path.join("model", "delay_model.pkl"), "wb") as f:
    pickle.dump(model_package, f)

print(f"✅ Success: Model and Encoders saved to model/delay_model.pkl")
print(f"Features trained: {', '.join(X.columns.tolist())}")