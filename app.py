import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, url_for
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import io
import base64

# Initialize Flask App
app = Flask(__name__)

# --- Configuration ---
MODEL_PATH = 'model.pkl'
ENCODERS_PATH = 'encoders.pkl'
# --- THIS IS THE ONLY LINE WE CHANGED ---
DATA_PATH = 'data/traffic_data.csv'  # Path to the data in the new folder
STATIC_FOLDER = 'static'
PLOT_FILE = 'vehicle_distribution.png'
PLOT_PATH = os.path.join(STATIC_FOLDER, PLOT_FILE)

# Ensure static folder exists
if not os.path.exists(STATIC_FOLDER):
    os.makedirs(STATIC_FOLDER)

# --- Helper Function: Generate and Save Plot ---
def generate_plot(df):
    """Generates a bar chart of vehicle counts by direction and saves it."""
    try:
        plt.figure(figsize=(8, 5))
        # Use a more visually appealing color palette
        colors = ['#4CAF50', '#FFC107', '#2196F3', '#F44336']
        df['Direction'].value_counts().plot(kind='bar', color=colors, rot=0)
        
        plt.title('Vehicle Count by Direction', fontsize=16)
        plt.xlabel('Direction', fontsize=12)
        plt.ylabel('Number of Vehicles', fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # Save the plot
        plt.savefig(PLOT_PATH)
        plt.close()  # Close the plot to free up memory
        print(f"Plot saved to {PLOT_PATH}")
    except Exception as e:
        print(f"Error generating plot: {e}")

# --- Route: Home Page (Dashboard) ---
@app.route('/')
def home():
    """Serves the main HTML dashboard."""
    # Check if model and plot exist
    model_exists = os.path.exists(MODEL_PATH)
    plot_exists = os.path.exists(PLOT_PATH)
    
    # Initialize variables
    data_html = "Data file not found. Please make sure `traffic_data.csv` is inside the `data` folder."
    stats_html = ""
    vehicle_types = ['Car', 'Truck', 'Bike', 'Bus', 'Auto'] # Default
    
    # Try to load data for overview
    if os.path.exists(DATA_PATH):
        try:
            df = pd.read_csv(DATA_PATH)
            # Get data for the overview table
            data_html = df.head().to_html(classes='table table-striped table-hover table-sm', index=False, border=0)
            # Get data for the stats table
            stats_html = df.describe().to_html(classes='table table-striped table-hover table-sm', border=0)
            # Get unique vehicle types for the prediction form dropdown
            vehicle_types = df['Vehicle_Type'].unique().tolist()
        except Exception as e:
            data_html = f"Error loading data: {e}"
    
    return render_template('index.html',
                           data_table=data_html,
                           stats_table=stats_html,
                           model_exists=model_exists,
                           plot_exists=plot_exists,
                           plot_file=PLOT_FILE,
                           vehicle_types=vehicle_types
                          )

# --- Route: Train Model ---
@app.route('/train', methods=['POST'])
def train_model():
    """Trains the Decision Tree model and saves it."""
    if not os.path.exists(DATA_PATH):
        return jsonify({'error': '`data/traffic_data.csv` not found.'}), 400
        
    try:
        # 1. Load Data
        df = pd.read_csv(DATA_PATH)
        
        # 2. Preprocess Data
        df = df.dropna()
        # Drop Vehicle_ID as it's just an identifier
        X = df.drop(['Vehicle_ID', 'Direction'], axis=1)
        y = df['Direction']

        # --- Encoding ---
        encoders = {}
        
        # Encode categorical features in X
        categorical_cols = ['Vehicle_Type']
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            encoders[col] = le  # Save the encoder
        
        # Encode target variable y
        le_target = LabelEncoder()
        y = le_target.fit_transform(y)
        encoders['Direction'] = le_target  # Save the target encoder
        
        # 3. Split Data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 4. Train Model
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X_train, y_train)
        
        # 5. Evaluate Model
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # 6. Save Model & Encoders
        joblib.dump(model, MODEL_PATH)
        joblib.dump(encoders, ENCODERS_PATH)
        
        # 7. Generate and save the visualization
        generate_plot(df)
        
        return jsonify({
            'message': 'Model trained successfully!',
            'accuracy': f'{accuracy * 100:.2f}%'
        })

    except Exception as e:
        return jsonify({'error': f'Error during training: {str(e)}'}), 500

# --- Route: Predict ---
@app.route('/predict', methods=['POST'])
def predict():
    """Predicts the next green signal based on form data."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODERS_PATH):
        return jsonify({'error': 'Model not trained. Please train the model first.'}), 400
    
    try:
        # 1. Load Model & Encoders
        model = joblib.load(MODEL_PATH)
        encoders = joblib.load(ENCODERS_PATH)
        
        # 2. Get data from JSON request
        data = request.json
        
        # 3. Extract and convert data
        distance = float(data['distance'])
        speed = float(data['speed'])
        arrival_time = float(data['arrival_time'])
        density = float(data['density'])
        vehicle_type = data['vehicle_type']
        
        # 4. Preprocess input data using saved encoders
        # Ensure Vehicle_Type is in the learned categories
        if vehicle_type not in encoders['Vehicle_Type'].classes_:
            return jsonify({'error': f'Unknown Vehicle_Type: {vehicle_type}. Trained on: {list(encoders["Vehicle_Type"].classes_)}'}), 400
            
        vehicle_type_encoded = encoders['Vehicle_Type'].transform([vehicle_type])[0]
        
        # Create the feature array in the correct order:
        # 'Distance', 'Speed', 'Arrival_Time', 'Vehicle_Type', 'Density'
        features = np.array([[
            distance,
            speed,
            arrival_time,
            vehicle_type_encoded,
            density
        ]])
        
        # 5. Predict
        prediction_encoded = model.predict(features)[0]
        
        # 6. Decode the prediction
        prediction_label = encoders['Direction'].inverse_transform([prediction_encoded])[0]
        
        # --- Rule-Based Comparison (as requested) ---
        # Simple priority: (Speed * Density) / (Distance + 1)
        priority = (speed * density) / (distance + 1)
        rule_based_decision = f"Rule-based Priority Score: {priority:.2f} (Higher is better)"
        
        return jsonify({
            'prediction_text': f'The next green signal should go to the {prediction_label} Direction.',
            'prediction_direction': prediction_label.lower(), # For CSS styling
            'rule_based': rule_based_decision
        })

    except Exception as e:
        return jsonify({'error': f'Error during prediction: {str(e)}'}), 500

# --- Run the App ---
if __name__ == '__main__':
    app.run(debug=True)

