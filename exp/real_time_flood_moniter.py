import time
import random
import numpy as np
import joblib
from flood_explanation import flood_symbolic_explanation, assess_risk_level, get_risk_emoji

def load_model():
    """Load the appropriate model"""
    try:
        # Try loading Random Forest model first
        model = joblib.load('flood_model_rf.pkl')
        model_type = 'rf'
        print("Loaded Random Forest model")
    except FileNotFoundError:
        try:
            # Try loading simple NN model
            model_data = joblib.load('simple_nn_model.pkl')
            model_type = 'simple_nn'
            print("Loaded Simple Neural Network model")
        except FileNotFoundError:
            print("No model found. Please train a model first.")
            return None, None, None
    
    try:
        scaler = joblib.load('flood_scaler.pkl')
        print("Loaded scaler")
    except FileNotFoundError:
        print("Scaler not found. Please train a model first.")
        return None, None, None
    
    return model, scaler, model_type

def predict_flood_risk(features, model, scaler, model_type):
    """Predict flood risk for given features"""
    # Scale features
    features_scaled = scaler.transform(features.reshape(1, -1))
    
    # Make prediction based on model type
    if model_type == 'rf':
        probability = model.predict_proba(features_scaled)[0][1]
        prediction = 1 if probability > 0.5 else 0
    elif model_type == 'simple_nn':
        # Simple NN prediction
        hidden = 1 / (1 + np.exp(-np.dot(features_scaled, model['weights1']) - model['bias1']))
        output = 1 / (1 + np.exp(-np.dot(hidden, model['weights2']) - model['bias2']))
        probability = output[0][0]
        prediction = 1 if probability > 0.5 else 0
    
    return prediction, probability

def simulate_real_time_data():
    """Simulate real-time sensor data"""
    return [
        random.uniform(0, 80),    # rainfall_24h
        random.uniform(0, 200),   # rainfall_72h  
        random.uniform(1, 5),     # river_level
        random.uniform(30, 95),   # drain_level
        random.uniform(30, 90),   # soil_moisture
        random.uniform(20, 35),   # temperature
        random.uniform(50, 95),   # humidity
        random.uniform(0, 20),    # wind_speed
        random.choice([0, 1]),    # urban_area
        random.uniform(1, 10)     # slope_angle
    ]

def monitor_flood_risk(update_interval=10):  # 10 seconds for demo (use 300=5min for real)
    """Continuous flood monitoring system"""
    
    # Load model first
    model, scaler, model_type = load_model()
    if model is None:
        return
    
    print("Starting Real-time Flood Monitoring System...")
    print("Press Ctrl+C to stop\n")
    
    try:
        while True:
            # Get simulated data (replace with actual API calls)
            current_data = simulate_real_time_data()
            
            # Make prediction
            prediction, probability = predict_flood_risk(
                np.array(current_data), model, scaler, model_type
            )
            
            # Get explanation
            explanations = flood_symbolic_explanation(current_data, prediction, probability)
            
            # Get risk level and emoji
            risk_level = assess_risk_level(current_data, probability)
            risk_emoji = get_risk_emoji(risk_level)
            
            # Display results
            print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}]")
            print(f"Status: {risk_emoji} {risk_level}")
            print(f"Prediction: {'FLOOD ALERT' if prediction == 1 else 'NORMAL CONDITIONS'}")
            print(f"Confidence: {probability:.2%}")
            
            # Show key factors (first 3 bullet points)
            key_factors = [exp for exp in explanations if '•' in exp][:3]
            if key_factors:
                print("Key Factors:")
                for factor in key_factors:
                    print(f"  {factor}")
            
            # Show critical values
            print("Critical Values:")
            if current_data[0] > 40:  # rainfall_24h
                print(f"  ⛈️  Rainfall (24h): {current_data[0]:.1f} mm")
            if current_data[2] > 3.5:  # river_level
                print(f"  🌊 River Level: {current_data[2]:.1f} m")
            if current_data[3] > 80:  # drain_level
                print(f"  🚧 Drain Level: {current_data[3]:.0f}%")
            if current_data[4] > 75:  # soil_moisture
                print(f"  💧 Soil Moisture: {current_data[4]:.0f}%")
            
            print("-" * 60)
            
            # Wait for next update
            time.sleep(update_interval)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
    except Exception as e:
        print(f"Error during monitoring: {e}")

if __name__ == "__main__":
    monitor_flood_risk(update_interval=5)  # 5 seconds for demo