import requests
import numpy as np
import time
from datetime import datetime, timedelta

# Your OpenWeatherMap API Key
API_KEY = "2baa3e5e87fe28fea0f92278898e94f6"  # Replace with your actual key

def get_weather_data(city_name):
    """Get real-time weather data from OpenWeatherMap"""
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city_name}&appid={API_KEY}"
        response = requests.get(url)
        data = response.json()
        
        if response.status_code != 200:
            print(f"Error: {data.get('message', 'Unknown error')}")
            return None
        
        # Extract relevant data
        weather_info = {
            'rainfall_1h': data.get('rain', {}).get('1h', 0) if 'rain' in data else 0,
            'temperature': round(data['main']['temp'] - 273.15, 1),
            'humidity': data['main']['humidity'],
            'wind_speed': data['wind']['speed'],
            'pressure': data['main']['pressure'],
            'city': data['name'],
            'country': data['sys']['country']
        }
        
        return weather_info
        
    except Exception as e:
        print(f"Error fetching weather data: {e}")
        return None

def estimate_rainfall_from_current():
    """Fallback estimation if historical API fails"""
    # Simple estimation - in real implementation, you'd have better logic
    return 0, 0

def estimate_river_level(rainfall_72h):
    """Simple river level estimation based on rainfall"""
    if rainfall_72h > 150:
        return 4.5  # Very high
    elif rainfall_72h > 100:
        return 3.8  # High
    elif rainfall_72h > 50:
        return 2.8  # Moderate
    else:
        return 1.8  # Normal

def estimate_drain_level(rainfall_24h, humidity):
    """Estimate drainage system capacity"""
    drain_level = min(100, (rainfall_24h / 20) * 40 + (humidity / 100) * 30)
    return drain_level

def estimate_soil_moisture(rainfall_72h, temperature):
    """Estimate soil moisture content"""
    base_moisture = min(95, (rainfall_72h / 100) * 60)
    adjusted_moisture = base_moisture - (temperature - 25) * 2
    return max(30, min(95, adjusted_moisture))

def get_historical_rainfall(city_name, api_key):
    """Get historical rainfall - SIMPLIFIED VERSION"""
    # For now, use fallback since historical API requires special access
    print("⚠️  Historical data API requires premium access. Using estimation.")
    return estimate_rainfall_from_current()

def load_model():
    """Load the trained model"""
    try:
        import joblib
        model = joblib.load('flood_model_rf.pkl')
        scaler = joblib.load('flood_scaler.pkl')
        return model, scaler, 'rf'
    except:
        print("Model not found. Please run flood_model.py first")
        return None, None, None

def predict_flood_risk(features, model, scaler, model_type):
    """Predict flood risk for given features"""
    if model_type == 'rf':
        features_scaled = scaler.transform(features.reshape(1, -1))
        probability = model.predict_proba(features_scaled)[0][1]
        prediction = 1 if probability > 0.5 else 0
        return prediction, probability
    return 0, 0  # Fallback

def flood_symbolic_explanation(features, prediction, probability):
    """Simplified explanation function"""
    explanations = []
    
    if prediction == 1:
        explanations.append("Flood risk detected based on current conditions")
    else:
        explanations.append("No immediate flood risk detected")
    
    return explanations

def assess_risk_level(features, probability):
    """Simple risk assessment"""
    if probability > 0.7:
        return "High Risk"
    elif probability > 0.4:
        return "Moderate Risk"
    else:
        return "Low Risk"

def get_risk_emoji(risk_level):
    """Get appropriate emoji for risk level"""
    if "High" in risk_level:
        return "🚨"
    elif "Moderate" in risk_level:
        return "⚠️"
    else:
        return "✅"

def monitor_real_city(city_name, update_interval=60):
    """Monitor real city using OpenWeatherMap data"""
    print(f"Starting real-time monitoring for {city_name}")
    print("=" * 60)
    
    # Load your trained model
    model, scaler, model_type = load_model()
    if model is None:
        return
    
    try:
        while True:
            # Get real weather data
            weather_data = get_weather_data(city_name)
            if not weather_data:
                print("Failed to get weather data. Retrying...")
                time.sleep(update_interval)
                continue
            
            # Get historical rainfall (simplified)
            historical_rainfall = get_historical_rainfall(city_name, API_KEY)
            
            # Create features
            rainfall_24h, rainfall_72h = historical_rainfall
            features = np.array([
                rainfall_24h,
                rainfall_72h,
                estimate_river_level(rainfall_72h),
                estimate_drain_level(rainfall_24h, weather_data['humidity']),
                estimate_soil_moisture(rainfall_72h, weather_data['temperature']),
                weather_data['temperature'],
                weather_data['humidity'],
                weather_data['wind_speed'],
                1,  # urban_area
                3.5  # slope_angle
            ])
            
            # Make prediction
            prediction, probability = predict_flood_risk(features, model, scaler, model_type)
            
            # Get explanation and risk level
            explanations = flood_symbolic_explanation(features, prediction, probability)
            risk_level = assess_risk_level(features, probability)
            risk_emoji = get_risk_emoji(risk_level)
            
            # Display results
            print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}]")
            print(f"Location: {weather_data['city']}, {weather_data['country']}")
            print(f"Status: {risk_emoji} {risk_level}")
            print(f"Prediction: {'FLOOD ALERT' if prediction == 1 else 'NO FLOOD RISK'}")
            print(f"Confidence: {probability:.2%}")
            
            # Show current weather
            print(f"\nCurrent Weather:")
            print(f"  Temperature: {weather_data['temperature']}°C")
            print(f"  Humidity: {weather_data['humidity']}%")
            print(f"  Rainfall (1h): {weather_data['rainfall_1h']} mm")
            print(f"  Wind Speed: {weather_data['wind_speed']} m/s")
            
            # Show explanations
            for exp in explanations:
                print(f"  {exp}")
            
            print("⚠️  Note: Using estimated data. Historical API requires premium access.")
            print("-" * 60)
            
            # Wait for next update
            time.sleep(update_interval)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
    except Exception as e:
        print(f"Error during monitoring: {e}")

if __name__ == "__main__":
    print("🌧️ Real-Time Flood Monitoring System")
    print("==========================================")
    
    # Get ANY city name from user
    city_name = input("\nEnter city name to monitor (e.g., Chennai, Mumbai, Delhi): ").strip()
    
    if not city_name:
        print("No city entered. Using Chennai as default.")
        city_name = "Chennai"
    
    print(f"\nStarting monitoring for: {city_name}")
    print("Press Ctrl+C to stop monitoring\n")
    
    # Start monitoring with 1-minute updates for demo
    monitor_real_city(city_name, update_interval=60)