import pandas as pd
import numpy as np
import os

# Simulated flood prediction dataset
def generate_flood_data(num_samples=1000):
    np.random.seed(42)
    
    data = {
        'rainfall_24h': np.random.exponential(15, num_samples),  # mm
        'rainfall_72h': np.random.exponential(45, num_samples),  # mm
        'river_level': np.random.normal(2.5, 1.2, num_samples),  # meters
        'drain_level': np.random.normal(60, 15, num_samples),    # % capacity
        'soil_moisture': np.random.normal(65, 20, num_samples),  # %
        'temperature': np.random.normal(25, 5, num_samples),     # °C
        'humidity': np.random.normal(75, 15, num_samples),       # %
        'wind_speed': np.random.exponential(8, num_samples),     # km/h
        'urban_area': np.random.choice([0, 1], num_samples, p=[0.4, 0.6]),
        'slope_angle': np.random.exponential(5, num_samples),    # degrees
        'flood_occurred': np.zeros(num_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create flood occurrences based on conditions
    flood_conditions = (
        (df['rainfall_24h'] > 50) |
        (df['rainfall_72h'] > 120) |
        (df['river_level'] > 4.0) |
        (df['drain_level'] > 85) |
        ((df['soil_moisture'] > 80) & (df['rainfall_24h'] > 30))
    )
    
    df['flood_occurred'] = flood_conditions.astype(int)
    
    # Add some noise
    noise = np.random.choice([0, 1], num_samples, p=[0.9, 0.1])
    df['flood_occurred'] = np.where(noise == 1, 1 - df['flood_occurred'], df['flood_occurred'])
    
    return df

# Generate and save data to a safe location
try:
    # Try saving to current directory first
    flood_df = generate_flood_data(1000)
    flood_df.to_csv('flood_data.csv', index=False)
    print("Flood dataset generated and saved to flood_data.csv!")
    
except PermissionError:
    # If permission denied, save to user's documents folder
    documents_path = os.path.join(os.path.expanduser('~'), 'Documents')
    file_path = os.path.join(documents_path, 'flood_data.csv')
    
    flood_df = generate_flood_data(1000)
    flood_df.to_csv(file_path, index=False)
    print(f"Flood dataset generated and saved to: {file_path}")
    
except Exception as e:
    print(f"Error: {e}")
    print("Trying alternative approach...")
    
    # Generate data without saving
    flood_df = generate_flood_data(1000)
    print("Data generated successfully! You can use it for training.")
    
    # Show sample of the data
    print("\nSample of generated data:")
    print(flood_df.head())