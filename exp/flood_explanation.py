import numpy as np

# Feature mapping
FEATURE_NAMES = [
    'rainfall_24h', 'rainfall_72h', 'river_level', 'drain_level',
    'soil_moisture', 'temperature', 'humidity', 'wind_speed',
    'urban_area', 'slope_angle'
]

def flood_symbolic_explanation(features, prediction, probability):
    """
    Generate human-readable explanations for flood predictions
    features: array of feature values
    prediction: 0 or 1 (no flood or flood)
    probability: model confidence
    """
    explanations = []
    
    # Convert features to dictionary with names
    feature_dict = {FEATURE_NAMES[i]: value for i, value in enumerate(features)}
    
    # Add confidence level
    confidence = "high" if probability > 0.7 or probability < 0.3 else "moderate"
    explanations.append(f"Prediction confidence: {confidence} ({probability:.2%})")
    
    if prediction == 1:  # Flood predicted
        explanations.append("Flood risk detected. Contributing factors:")
        
        # Rainfall analysis
        if feature_dict['rainfall_24h'] > 40:
            explanations.append(f"• Heavy rainfall in last 24 hours ({feature_dict['rainfall_24h']:.1f} mm)")
        elif feature_dict['rainfall_24h'] > 20:
            explanations.append(f"• Moderate rainfall in last 24 hours ({feature_dict['rainfall_24h']:.1f} mm)")
        
        if feature_dict['rainfall_72h'] > 100:
            explanations.append(f"• Very high cumulative rainfall in last 72 hours ({feature_dict['rainfall_72h']:.1f} mm)")
        elif feature_dict['rainfall_72h'] > 60:
            explanations.append(f"• High cumulative rainfall in last 72 hours ({feature_dict['rainfall_72h']:.1f} mm)")
        
        # River level analysis
        if feature_dict['river_level'] > 4.0:
            explanations.append(f"• Critical river level ({feature_dict['river_level']:.1f} meters)")
        elif feature_dict['river_level'] > 3.0:
            explanations.append(f"• Elevated river level ({feature_dict['river_level']:.1f} meters)")
        
        # Drainage analysis
        if feature_dict['drain_level'] > 80:
            explanations.append(f"• Drainage systems near capacity ({feature_dict['drain_level']:.0f}%)")
        
        # Soil moisture analysis
        if feature_dict['soil_moisture'] > 75:
            explanations.append(f"• Saturated soil conditions ({feature_dict['soil_moisture']:.0f}% moisture)")
        
        # Urban area risk
        if feature_dict['urban_area'] == 1:
            explanations.append("• Urban area with reduced natural drainage")
        
        # Slope angle risk
        if feature_dict['slope_angle'] < 2:
            explanations.append(f"• Flat terrain (slope: {feature_dict['slope_angle']:.1f}°) - poor water runoff")
        
        # Recommendations
        explanations.append("\nRecommended actions:")
        explanations.append("• Monitor water levels continuously")
        explanations.append("• Prepare evacuation plans if in low-lying areas")
        explanations.append("• Clear drainage systems")
        explanations.append("• Stay updated with weather forecasts")
        
    else:  # No flood predicted
        explanations.append("No immediate flood risk detected. Favorable conditions:")
        
        # Positive factors
        if feature_dict['rainfall_24h'] < 10:
            explanations.append(f"• Light rainfall in last 24 hours ({feature_dict['rainfall_24h']:.1f} mm)")
        
        if feature_dict['river_level'] < 2.0:
            explanations.append(f"• Normal river level ({feature_dict['river_level']:.1f} meters)")
        
        if feature_dict['drain_level'] < 50:
            explanations.append(f"• Adequate drainage capacity ({feature_dict['drain_level']:.0f}%)")
        
        if feature_dict['soil_moisture'] < 50:
            explanations.append(f"• Dry soil conditions ({feature_dict['soil_moisture']:.0f}% moisture)")
        
        # Preventive recommendations
        explanations.append("\nMaintenance recommendations:")
        explanations.append("• Continue monitoring weather patterns")
        explanations.append("• Ensure drainage systems remain clear")
        explanations.append("• Review emergency preparedness plans")
    
    return explanations

def assess_risk_level(features, probability):
    """Calculate a comprehensive risk score"""
    risk_score = 0
    
    # Weighted risk factors
    weights = {
        'rainfall_24h': 0.25,
        'rainfall_72h': 0.20,
        'river_level': 0.20,
        'drain_level': 0.15,
        'soil_moisture': 0.10,
        'urban_area': 0.10
    }
    
    # Convert features to dictionary with names
    feature_dict = {FEATURE_NAMES[i]: value for i, value in enumerate(features)}
    
    # Calculate risk based on feature values
    if feature_dict['rainfall_24h'] > 40:
        risk_score += weights['rainfall_24h'] * 1.0
    elif feature_dict['rainfall_24h'] > 20:
        risk_score += weights['rainfall_24h'] * 0.5
    
    if feature_dict['rainfall_72h'] > 100:
        risk_score += weights['rainfall_72h'] * 1.0
    elif feature_dict['rainfall_72h'] > 60:
        risk_score += weights['rainfall_72h'] * 0.6
    
    if feature_dict['river_level'] > 4.0:
        risk_score += weights['river_level'] * 1.0
    elif feature_dict['river_level'] > 3.0:
        risk_score += weights['river_level'] * 0.6
    
    if feature_dict['drain_level'] > 80:
        risk_score += weights['drain_level'] * 1.0
    elif feature_dict['drain_level'] > 60:
        risk_score += weights['drain_level'] * 0.5
    
    if feature_dict['soil_moisture'] > 75:
        risk_score += weights['soil_moisture'] * 1.0
    elif feature_dict['soil_moisture'] > 60:
        risk_score += weights['soil_moisture'] * 0.5
    
    if feature_dict['urban_area'] == 1:
        risk_score += weights['urban_area'] * 1.0
    
    # Adjust with model probability
    final_risk = (risk_score * 0.7) + (probability * 0.3)
    
    if final_risk > 0.7:
        return "High Risk"
    elif final_risk > 0.4:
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

def get_feature_display_name(feature_name):
    """Convert feature names to display-friendly format"""
    display_names = {
        'rainfall_24h': 'Rainfall (24h)',
        'rainfall_72h': 'Rainfall (72h)',
        'river_level': 'River Level',
        'drain_level': 'Drain Level',
        'soil_moisture': 'Soil Moisture',
        'temperature': 'Temperature',
        'humidity': 'Humidity',
        'wind_speed': 'Wind Speed',
        'urban_area': 'Urban Area',
        'slope_angle': 'Slope Angle'
    }
    return display_names.get(feature_name, feature_name)

# Test the functions
if __name__ == "__main__":
    # Test with sample data
    sample_features = [65.2, 145.3, 4.2, 92.1, 83.5, 22.1, 88.2, 12.3, 1, 1.5]
    prediction = 1
    probability = 0.82
    
    print("Testing flood explanation system...")
    print("=" * 50)
    
    explanations = flood_symbolic_explanation(sample_features, prediction, probability)
    risk_level = assess_risk_level(sample_features, probability)
    risk_emoji = get_risk_emoji(risk_level)
    
    print(f"Risk Level: {risk_emoji} {risk_level}")
    print(f"Probability: {probability:.2%}")
    print("\nExplanation:")
    for exp in explanations:
        print(f"  {exp}")
    
    print("\nFeature Values:")
    for i, value in enumerate(sample_features):
        feature_name = get_feature_display_name(FEATURE_NAMES[i])
        print(f"  {feature_name}: {value}")