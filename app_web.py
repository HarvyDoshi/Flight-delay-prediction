"""
Flight Delay Prediction - Web Interface
Simple Flask web app to make predictions using the trained model
"""

from flask import Flask, render_template_string, request, jsonify
import pickle
import pandas as pd
import json

# Load the model
print("Loading model...")
with open("model/delay_model.pkl", "rb") as f:
    payload = pickle.load(f)
    model = payload["model"]
    feature_names = payload["feature_names"]
    performance = payload.get("performance", {})
    historical_window = payload.get("historical_window", 7)

print(f"✓ Model loaded successfully")
print(f"✓ Test MAE: {performance.get('test_mae', 'N/A')} minutes")
print(f"✓ Features required: {len(feature_names)}")

# Define preset scenarios
SCENARIOS = {
    "Morning Flight - Good History": {
        'month': 1, 'day_of_week': 2, 'hour': 8, 'distance': 800,
        'dep_delay': 0, 'carrier_delay': 0, 'weather_delay': 0, 
        'nas_delay': 0, 'security_delay': 0, 'late_aircraft_delay': 0,
        'route_delay_7d': -5, 'route_delay_std_7d': 3, 'route_delay_max_7d': 10,
        'route_flights_7d': 14, 'airline_delay_7d': -3, 'airline_ontime_rate_7d': 0.85,
        'origin_dep_delay_7d': 2, 'origin_traffic_7d': 120, 'dest_arr_delay_7d': -2,
        'dest_traffic_7d': 150, 'is_weekend': 0, 'is_morning': 1, 'is_afternoon': 0
    },
    "Evening Flight - Delay History": {
        'month': 1, 'day_of_week': 6, 'hour': 20, 'distance': 1200,
        'dep_delay': 15, 'carrier_delay': 5, 'weather_delay': 0,
        'nas_delay': 8, 'security_delay': 0, 'late_aircraft_delay': 2,
        'route_delay_7d': 18, 'route_delay_std_7d': 12, 'route_delay_max_7d': 45,
        'route_flights_7d': 14, 'airline_delay_7d': 12, 'airline_ontime_rate_7d': 0.65,
        'origin_dep_delay_7d': 15, 'origin_traffic_7d': 200, 'dest_arr_delay_7d': 20,
        'dest_traffic_7d': 180, 'is_weekend': 1, 'is_morning': 0, 'is_afternoon': 0
    },
    "Weekday Afternoon - Typical": {
        'month': 1, 'day_of_week': 3, 'hour': 14, 'distance': 600,
        'dep_delay': 3, 'carrier_delay': 0, 'weather_delay': 0,
        'nas_delay': 3, 'security_delay': 0, 'late_aircraft_delay': 0,
        'route_delay_7d': 2, 'route_delay_std_7d': 8, 'route_delay_max_7d': 25,
        'route_flights_7d': 14, 'airline_delay_7d': 5, 'airline_ontime_rate_7d': 0.78,
        'origin_dep_delay_7d': 8, 'origin_traffic_7d': 180, 'dest_arr_delay_7d': 6,
        'dest_traffic_7d': 160, 'is_weekend': 0, 'is_morning': 0, 'is_afternoon': 1
    },
    "Short Hop - Early Morning": {
        'month': 1, 'day_of_week': 1, 'hour': 6, 'distance': 300,
        'dep_delay': -2, 'carrier_delay': 0, 'weather_delay': 0,
        'nas_delay': 0, 'security_delay': 0, 'late_aircraft_delay': 0,
        'route_delay_7d': -8, 'route_delay_std_7d': 5, 'route_delay_max_7d': 5,
        'route_flights_7d': 21, 'airline_delay_7d': -5, 'airline_ontime_rate_7d': 0.92,
        'origin_dep_delay_7d': -3, 'origin_traffic_7d': 80, 'dest_arr_delay_7d': -5,
        'dest_traffic_7d': 90, 'is_weekend': 0, 'is_morning': 1, 'is_afternoon': 0
    },
    "Long Haul - Peak Time": {
        'month': 1, 'day_of_week': 4, 'hour': 17, 'distance': 2500,
        'dep_delay': 8, 'carrier_delay': 3, 'weather_delay': 0,
        'nas_delay': 5, 'security_delay': 0, 'late_aircraft_delay': 0,
        'route_delay_7d': 10, 'route_delay_std_7d': 15, 'route_delay_max_7d': 60,
        'route_flights_7d': 7, 'airline_delay_7d': 8, 'airline_ontime_rate_7d': 0.72,
        'origin_dep_delay_7d': 12, 'origin_traffic_7d': 250, 'dest_arr_delay_7d': 10,
        'dest_traffic_7d': 220, 'is_weekend': 0, 'is_morning': 0, 'is_afternoon': 1
    }
}

app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Flight Delay Predictor</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 900px;
            margin: 40px auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        }
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 10px;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 14px;
        }
        .model-info {
            background: #f0f4ff;
            padding: 15px;
            border-radius: 5px;
            margin-bottom: 25px;
            border-left: 4px solid #667eea;
        }
        .model-info h3 {
            margin-top: 0;
            color: #667eea;
        }
        .stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 10px;
            margin-top: 10px;
        }
        .stat-item {
            background: white;
            padding: 10px;
            border-radius: 5px;
            text-align: center;
        }
        .stat-value {
            font-size: 24px;
            font-weight: bold;
            color: #667eea;
        }
        .stat-label {
            font-size: 12px;
            color: #666;
            margin-top: 5px;
        }
        label {
            display: block;
            margin: 15px 0 5px 0;
            font-weight: bold;
            color: #333;
        }
        select {
            width: 100%;
            padding: 12px;
            border: 2px solid #ddd;
            border-radius: 5px;
            font-size: 16px;
            background: white;
            cursor: pointer;
            transition: border-color 0.3s;
        }
        select:focus {
            outline: none;
            border-color: #667eea;
        }
        button {
            width: 100%;
            padding: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 5px;
            font-size: 18px;
            font-weight: bold;
            cursor: pointer;
            margin-top: 20px;
            transition: transform 0.2s;
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        button:active {
            transform: translateY(0);
        }
        #result {
            margin-top: 25px;
            padding: 20px;
            border-radius: 5px;
            display: none;
        }
        .result-early {
            background: #d4edda;
            border-left: 4px solid #28a745;
        }
        .result-ontime {
            background: #d1ecf1;
            border-left: 4px solid #17a2b8;
        }
        .result-slight {
            background: #fff3cd;
            border-left: 4px solid #ffc107;
        }
        .result-delayed {
            background: #f8d7da;
            border-left: 4px solid #dc3545;
        }
        .result-major {
            background: #f5c6cb;
            border-left: 4px solid #bd2130;
        }
        .prediction-value {
            font-size: 36px;
            font-weight: bold;
            margin: 10px 0;
        }
        .scenario-details {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 5px;
            margin: 15px 0;
            font-size: 14px;
        }
        .scenario-details h4 {
            margin-top: 0;
            color: #495057;
        }
        .detail-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin-top: 10px;
        }
        .detail-item {
            background: white;
            padding: 8px;
            border-radius: 3px;
            font-size: 12px;
        }
        .detail-item strong {
            color: #667eea;
        }
        .loading {
            text-align: center;
            padding: 20px;
            color: #667eea;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>✈️ Flight Delay Predictor</h1>
        <p class="subtitle">ML-powered prediction system using {{ historical_window }}-day historical data</p>
        
        <div class="model-info">
            <h3>📊 Model Performance</h3>
            <div class="stats">
                <div class="stat-item">
                    <div class="stat-value">{{ performance.test_mae|round(2) }}</div>
                    <div class="stat-label">Avg Error (min)</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ performance.test_within_15min|round(1) }}%</div>
                    <div class="stat-label">Within ±15 min</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ performance.r2|round(3) }}</div>
                    <div class="stat-label">R² Score</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{{ num_features }}</div>
                    <div class="stat-label">Features Used</div>
                </div>
            </div>
        </div>
        
        <form id="predictionForm">
            <label for="scenario">Select Flight Scenario:</label>
            <select id="scenario" name="scenario">
                {% for scenario_name in scenarios %}
                <option value="{{ scenario_name }}">{{ scenario_name }}</option>
                {% endfor %}
            </select>
            
            <button type="submit">🔮 Predict Delay</button>
        </form>
        
        <div id="result"></div>
    </div>
    
    <script>
        document.getElementById('predictionForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const scenario = document.getElementById('scenario').value;
            const resultDiv = document.getElementById('result');
            
            resultDiv.style.display = 'block';
            resultDiv.className = '';
            resultDiv.innerHTML = '<div class="loading">⏳ Making prediction...</div>';
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({scenario: scenario})
                });
                
                const data = await response.json();
                
                let categoryClass = 'result-ontime';
                let categoryIcon = '✅';
                if (data.prediction < -10) {
                    categoryClass = 'result-early';
                    categoryIcon = '🎯';
                } else if (data.prediction >= -10 && data.prediction < 5) {
                    categoryClass = 'result-ontime';
                    categoryIcon = '✅';
                } else if (data.prediction >= 5 && data.prediction < 15) {
                    categoryClass = 'result-slight';
                    categoryIcon = '⚠️';
                } else if (data.prediction >= 15 && data.prediction < 30) {
                    categoryClass = 'result-delayed';
                    categoryIcon = '⏰';
                } else {
                    categoryClass = 'result-major';
                    categoryIcon = '🚨';
                }
                
                resultDiv.className = categoryClass;
                resultDiv.innerHTML = `
                    <h3>${categoryIcon} ${data.category}</h3>
                    <div class="prediction-value">${data.prediction > 0 ? '+' : ''}${data.prediction.toFixed(0)} minutes</div>
                    <p><strong>Confidence Interval:</strong> ±${data.confidence_interval.toFixed(1)} minutes</p>
                    <p><em>${data.interpretation}</em></p>
                    
                    <div class="scenario-details">
                        <h4>📋 Scenario Details</h4>
                        <div class="detail-grid">
                            <div class="detail-item"><strong>Distance:</strong> ${data.details.distance} mi</div>
                            <div class="detail-item"><strong>Time:</strong> ${data.details.hour}:00 ${data.details.time_category}</div>
                            <div class="detail-item"><strong>Day:</strong> ${data.details.day_name}</div>
                            <div class="detail-item"><strong>Dep Delay:</strong> ${data.details.dep_delay > 0 ? '+' : ''}${data.details.dep_delay} min</div>
                            <div class="detail-item"><strong>Route Avg:</strong> ${data.details.route_delay_7d > 0 ? '+' : ''}${data.details.route_delay_7d} min (7d)</div>
                            <div class="detail-item"><strong>Airline:</strong> ${(data.details.airline_ontime_rate_7d * 100).toFixed(0)}% on-time</div>
                        </div>
                    </div>
                    
                    <p style="margin-top: 15px; font-size: 12px; color: #666;">
                        <strong>Model Info:</strong> Based on ${data.historical_window}-day rolling averages. 
                        ${data.accuracy_info}
                    </p>
                `;
            } catch (error) {
                resultDiv.className = 'result-major';
                resultDiv.innerHTML = `<h3>❌ Error</h3><p>Failed to make prediction: ${error.message}</p>`;
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(
        HTML_TEMPLATE,
        scenarios=SCENARIOS.keys(),
        performance=performance,
        historical_window=historical_window,
        num_features=len(feature_names)
    )

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    scenario_name = data['scenario']
    
    # Get features for the selected scenario
    features_dict = SCENARIOS[scenario_name]
    
    # Create DataFrame with features in correct order
    df = pd.DataFrame([features_dict])[feature_names]
    
    # Make prediction
    prediction = model.predict(df)[0]
    
    # Calculate confidence interval (using RMSE from model performance)
    rmse = performance.get('test_rmse', 13.79)
    confidence_interval = rmse * 0.674  # ~50% confidence interval
    
    # Categorize the delay
    if prediction < -10:
        category = "EARLY ARRIVAL"
        interpretation = "Flight expected to arrive ahead of schedule"
    elif prediction < 5:
        category = "ON-TIME"
        interpretation = "Flight on track for on-time arrival"
    elif prediction < 15:
        category = "SLIGHT DELAY"
        interpretation = "Minor delay expected"
    elif prediction < 30:
        category = "MODERATE DELAY"
        interpretation = "Significant delay likely"
    else:
        category = "MAJOR DELAY"
        interpretation = "Substantial delay expected"
    
    # Day names
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    # Time category
    hour = features_dict['hour']
    if hour < 6:
        time_category = "Night"
    elif hour < 12:
        time_category = "Morning"
    elif hour < 17:
        time_category = "Afternoon"
    else:
        time_category = "Evening"
    
    return jsonify({
        'prediction': float(prediction),
        'category': category,
        'interpretation': interpretation,
        'confidence_interval': float(confidence_interval),
        'historical_window': historical_window,
        'accuracy_info': f"{performance.get('test_within_15min', 82.2):.1f}% of predictions are within ±15 minutes",
        'details': {
            'distance': features_dict['distance'],
            'hour': features_dict['hour'],
            'time_category': time_category,
            'day_name': day_names[features_dict['day_of_week']],
            'dep_delay': features_dict['dep_delay'],
            'route_delay_7d': features_dict['route_delay_7d'],
            'airline_ontime_rate_7d': features_dict['airline_ontime_rate_7d']
        }
    })

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 FLIGHT DELAY PREDICTION WEB APP")
    print("="*70)
    print(f"✓ Model loaded: {len(feature_names)} features")
    print(f"✓ Test MAE: {performance.get('test_mae', 'N/A')} minutes")
    print(f"✓ Accuracy: {performance.get('test_within_15min', 82.2):.1f}% within ±15 min")
    print(f"✓ {len(SCENARIOS)} preset scenarios available")
    print("="*70)
    print("\n📱 Open your browser and go to: http://127.0.0.1:5000")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
