import numpy as np
import pandas as pd
import joblib
from flood_explanation import flood_symbolic_explanation, assess_risk_level

def load_model():
    """Load the appropriate model"""
    try:
        # Try loading Random Forest model first
        model = joblib.load('flood_model_rf.pkl')
        model_type = 'rf'
    except FileNotFoundError:
        try:
            # Try loading simple NN model
            model_data = joblib.load('simple_nn_model.pkl')
            model_type = 'simple_nn'
        except FileNotFoundError:
            print("No model found. Please train a model first.")
            return None, None, None
    
    scaler = joblib.load('flood_scaler.pkl')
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

def main():
    print("Flood Prediction System")
    print("=" * 50)
    
    # Load model
    model, scaler, model_type = load_model()
    if model is None:
        return
    
    # Sample test cases
    test_cases = [
        [65.2, 145.3, 4.2, 92.1, 83.5, 22.1, 88.2, 12.3, 1, 1.5],
        [28.7, 85.4, 3.1, 72.3, 68.9, 24.5, 76.8, 8.9, 1, 3.2],
        [8.3, 35.6, 1.8, 42.1, 45.2, 26.3, 65.4, 6.2, 0, 5.7]
    ]
    
    for i, features in enumerate(test_cases, 1):
        print(f"\n{'='*60}")
        print(f"TEST CASE {i}")
        print(f"{'='*60}")
        
        # Make prediction
        prediction, probability = predict_flood_risk(
            np.array(features), model, scaler, model_type
        )
        
        # Get explanation
        explanations = flood_symbolic_explanation(features, prediction, probability)
        
        # Get risk level
        risk_level = assess_risk_level(features, probability)
        
        print(f"Prediction: {'FLOOD RISK' if prediction == 1 else 'NO FLOOD RISK'}")
        print(f"Risk Level: {risk_level}")
        print(f"Probability: {probability:.2%}")
        print(f"Model Type: {'Random Forest' if model_type == 'rf' else 'Simple Neural Network'}")
        print("\nExplanation:")
        for exp in explanations:
            print(f"  {exp}")
        
        print(f"\nRaw features:")
        feature_names = ['Rainfall (24h)', 'Rainfall (72h)', 'River Level', 'Drain Level', 
                        'Soil Moisture', 'Temperature', 'Humidity', 'Wind Speed', 
                        'Urban Area', 'Slope Angle']
        for name, value in zip(feature_names, features):
            print(f"  {name}: {value}")

if __name__ == "__main__":
    main()