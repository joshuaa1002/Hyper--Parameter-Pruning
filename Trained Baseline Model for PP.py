import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers



#Uploading and reading dataset file-----------------------------------------------------
try:
    df = pd.read_csv('weatherHistory.csv') #Read the file 
except FileNotFoundError:
    print("Error")
    df = None 

if df is not None:
    print("\nFirst 5 rows of the dataset:")
    display(df.head())
    print("\nDataset Information:")
    df.info()


#Data Preprocessing
#---------------------------------------------------------------------------------------

# Convert 'Formatted Date' to datetime and extract features
# We'll use 'Temperature (C)' as the target variable for regression
if df is not None:
    df['Formatted Date'] = pd.to_datetime(df['Formatted Date'], utc=True)
    df['Hour'] = df['Formatted Date'].dt.hour
    df['Month'] = df['Formatted Date'].dt.month
    df['Year'] = df['Formatted Date'].dt.year
    df['DayOfWeek'] = df['Formatted Date'].dt.dayofweek

    # Define features (X) and target (y)
    #Limiting input layer to 10 features for simplicity
    # Dropping original date, text summary columns,'Loud Cover' and 'Precip Type'
 
    features = ['Hour', 'Month', 'Year', 'DayOfWeek', 'Apparent Temperature (C)', 
                'Humidity', 'Wind Speed (km/h)', 'Wind Bearing (degrees)', 
                'Visibility (km)', 'Pressure (millibars)']
    target = 'Temperature (C)'

    X = df[features]
    y = df[target]

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Data preprocessing complete.")
    print(f"Training features shape: {X_train.shape}")
    print(f"Testing features shape: {X_test.shape}")
    print(f"Training target shape: {y_train.shape}")
    print(f"Testing target shape: {y_test.shape}")
else:
    print("Data Frame error")



#Baseline Model
#----------------------------------------------------------------------------------------

if 'X_train' in locals() and 'y_train' in locals():
    # Define the model
    # We want more parameters than data points (overparametrized) to test parameter pruning methods
    # Input layer with 10 features
    # Hidden layers with a large number of neurons
    # Output layer with 1 neuron for regression

    model = keras.Sequential([
        layers.Dense(512, activation='relu', input_shape=(X_train.shape[1],)),
        layers.Dropout(0.2),
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(256, activation='relu'),
        layers.Dense(1) # Output layer for regression
    ])

    # Compile the model
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    print("Model Summary:")
    model.summary()

    # Train the model
    history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.2, verbose=1)

    print("\nModel training complete.")

