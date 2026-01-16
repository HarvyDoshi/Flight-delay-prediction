import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import pickle
import os

# 1. LOAD MODEL & ENCODERS
try:
    with open("model/delay_model.pkl", "rb") as f:
        payload = pickle.load(f)
        model = payload["model"]
        encoders = payload["encoders"] # This fixes the 'not defined' error
except Exception as e:
    print(f"Error: Could not load model. Run setup_and_train.py first. Details: {e}")

def predict_delay():
    try:
        # Collect data
        data = {
            'Airline': [airline_var.get()],
            'Source': [source_var.get()],
            'Destination': [dest_var.get()],
            'Month': [int(month_spn.get())],
            'DayOfWeek': [int(dow_spn.get())],
            'Hour': [int(hour_spn.get())],
            'Distance': [float(dist_ent.get())],
            'Weather': [weather_var.get()],
            'WindSpeed': [float(wind_ent.get())],
            'Visibility': [float(vis_ent.get())],
            'TrafficLevel': [traffic_var.get()]
        }
        
        df = pd.DataFrame(data)

        # 2. Transform input using the loaded encoders
        for col in ['Airline', 'Source', 'Destination', 'Weather', 'TrafficLevel']:
            df[col] = encoders[col].transform(df[col])

        # 3. Predict
        prediction = model.predict(df)[0]
        prob = model.predict_proba(df)[0][1]

        if prediction == 1:
            result_label.config(text=f"🚨 DELAYED ({prob:.1%})", fg="red")
        else:
            result_label.config(text=f"✅ ON TIME ({(1-prob):.1%})", fg="green")
    except Exception as e:
        messagebox.showerror("Error", f"Input Error: {e}")

# --- GUI CODE ---
root = tk.Tk()
root.title("Flight Predictor v2")
root.geometry("400x700")

# Variables
airline_var = tk.StringVar(value="Indigo")
source_var = tk.StringVar(value="DEL")
dest_var = tk.StringVar(value="BOM")
weather_var = tk.StringVar(value="Clear")
traffic_var = tk.StringVar(value="Medium")

tk.Label(root, text="Flight Delay Predictor", font=("Arial", 14, "bold")).pack(pady=10)

# Categories (Dropdowns)
for lbl, var, opts in [
    ("Airline", airline_var, ['Indigo', 'AirIndia', 'Vistara', 'SpiceJet', 'AirAsia']),
    ("Source", source_var, ['DEL', 'BOM', 'BLR', 'HYD', 'CCU']),
    ("Destination", dest_var, ['DEL', 'BOM', 'BLR', 'HYD', 'CCU']),
    ("Weather", weather_var, ['Clear', 'Cloudy', 'Rain', 'Storm', 'Fog']),
    ("Traffic", traffic_var, ['Low', 'Medium', 'High'])
]:
    tk.Label(root, text=lbl).pack()
    ttk.Combobox(root, textvariable=var, values=opts, state="readonly").pack()

# Numerical Inputs
tk.Label(root, text="Month (1-12)").pack()
month_spn = tk.Spinbox(root, from_=1, to=12); month_spn.pack()
tk.Label(root, text="Hour (0-23)").pack()
hour_spn = tk.Spinbox(root, from_=0, to=23); hour_spn.pack()
tk.Label(root, text="Day of Week (0-6)").pack()
dow_spn = tk.Spinbox(root, from_=0, to=6); dow_spn.pack()

tk.Label(root, text="Distance (km)").pack()
dist_ent = tk.Entry(root); dist_ent.insert(0, "800"); dist_ent.pack()
tk.Label(root, text="Wind Speed (km/h)").pack()
wind_ent = tk.Entry(root); wind_ent.insert(0, "10"); wind_ent.pack()
tk.Label(root, text="Visibility (km)").pack()
vis_ent = tk.Entry(root); vis_ent.insert(0, "10"); vis_ent.pack()

tk.Button(root, text="Predict Delay", command=predict_delay, bg="#2196F3", fg="white", font=("Arial", 10, "bold")).pack(pady=20)
result_label = tk.Label(root, text="", font=("Arial", 12, "bold"))
result_label.pack()

root.mainloop()