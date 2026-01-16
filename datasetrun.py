import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle
import os
from sklearn.preprocessing import LabelEncoder

# --- 1. GENERATE THE DATASET ---
print("Creating dataset with 11 parameters...")
np.random.seed(42)
n = 50000
data = {
    'Airline': np.random.choice(['Indigo', 'AirIndia', 'Vistara', 'SpiceJet', 'AirAsia'], n),
    'Source': np.random.choice(['DEL', 'BOM', 'BLR', 'HYD', 'CCU'], n),
    'Destination': np.random.choice(['DEL', 'BOM', 'BLR', 'HYD', 'CCU'], n),
    'Month': np.random.randint(1, 13, n),
    'DayOfWeek': np.random.randint(0, 7, n),
    'Hour': np.random.randint(0, 24, n),
    'Distance': np.random.randint(200, 3000, n),
    'Weather': np.random.choice(['Clear', 'Cloudy', 'Rain', 'Storm', 'Fog'], n),
    'WindSpeed': np.random.uniform(0, 60, n),
    'Visibility': np.random.uniform(0.5, 10, n),
    'TrafficLevel': np.random.choice(['Low', 'Medium', 'High'], n)
}
df = pd.DataFrame(data)

# Artificial logic for delays (Storms, High Traffic, and Night hours)
prob = 0.05
prob += np.where(df['Weather'] == 'Storm', 0.45, 0)
prob += np.where(df['TrafficLevel'] == 'High', 0.25, 0)
prob += np.where(df['Hour'] > 21, 0.15, 0)
df['Delayed'] = (np.random.random(n) < np.clip(prob, 0, 0.95)).astype(int)

df.to_csv('flight_data_v2.csv', index=False)
print("✅ Created flight_data_v2.csv")

# --- 2. TRAIN THE MODEL ---
print("Training the model...")
encoders = {}
cat_cols = ['Airline', 'Source', 'Destination', 'Weather', 'TrafficLevel']

# Encode the text columns
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop('Delayed', axis=1)
y = df['Delayed']

model = lgb.LGBMClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# --- 3. SAVE THE MODEL AND ENCODERS ---
os.makedirs("model", exist_ok=True)
with open("model/delay_model.pkl", "wb") as f:
    # We save a dictionary containing both the model and the encoders
    pickle.dump({"model": model, "encoders": encoders}, f)

print("✅ SUCCESS: Model and Encoders saved to model/delay_model.pkl")