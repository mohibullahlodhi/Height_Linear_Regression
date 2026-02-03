from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the trained model and scaler
model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
scaler_path = os.path.join(os.path.dirname(__file__), 'scaler.pkl')

# Load model and scaler
with open(model_path, 'rb') as f:
    regression_model = pickle.load(f)

with open(scaler_path, 'rb') as f:
    scaler = pickle.load(f)


@app.route('/')
def home():
    """Render the home page with the prediction form"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Make a prediction based on weight input"""
    try:
        # Get weight from the request
        data = request.get_json()
        weight = float(data['weight'])
        
        # Validate input
        if weight <= 0:
            return jsonify({'error': 'Weight must be greater than 0'}), 400
        
        # Scale the weight using the same scaler from training
        weight_scaled = scaler.transform([[weight]])
        
        # Make prediction
        predicted_height = regression_model.predict(weight_scaled)[0]
        
        # Return the prediction
        return jsonify({
            'success': True,
            'weight': weight,
            'predicted_height': round(predicted_height, 2),
            'message': f"A person weighing {weight} kg is predicted to be {round(predicted_height, 2)} cm tall"
        })
    
    except ValueError:
        return jsonify({'error': 'Please enter a valid number for weight'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/info', methods=['GET'])
def info():
    """Get model information"""
    try:
        coefficient = regression_model.coef_[0]
        intercept = regression_model.intercept_
        
        return jsonify({
            'coefficient': round(coefficient, 4),
            'intercept': round(intercept, 2),
            'equation': f"Height = {round(coefficient, 4)} × Weight + {round(intercept, 2)}"
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
