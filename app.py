# deployment/app.py
from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import numpy as np
from datetime import datetime
import logging
import os
import sys

# Add the current directory to path to import model_utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model_utils import load_model, make_prediction, get_risk_score, validate_input

# Initialize Flask app
app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model at startup
try:
    model = load_model()
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model = None

# HTML template for the form interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Hotel Booking Cancellation Predictor</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
        .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
        h1 { color: #2c3e50; text-align: center; }
        .form-group { margin: 15px 0; }
        label { display: block; margin-bottom: 5px; font-weight: bold; }
        input, select { width: 100%; padding: 8px; margin-bottom: 10px; border: 1px solid #ddd; border-radius: 4px; }
        button { background-color: #3498db; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
        button:hover { background-color: #2980b9; }
        .result { margin-top: 20px; padding: 15px; border-radius: 5px; }
        .high-risk { background-color: #ffebee; border-left: 5px solid #f44336; }
        .medium-risk { background-color: #fff3e0; border-left: 5px solid #ff9800; }
        .low-risk { background-color: #e8f5e8; border-left: 5px solid #4caf50; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Hotel Booking Cancellation Predictor</h1>
        
        <form id="predictionForm">
            <div class="form-group">
                <label>Hotel Type:</label>
                <select name="hotel" required>
                    <option value="">Select Hotel Type</option>
                    <option value="Resort Hotel">Resort Hotel</option>
                    <option value="City Hotel">City Hotel</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Lead Time (days between booking and arrival):</label>
                <input type="number" name="lead_time" required min="0" max="737">
            </div>
            
            <div class="form-group">
                <label>Arrival Date Year:</label>
                <select name="arrival_date_year" required>
                    <option value="2024">2024</option>
                    <option value="2025">2025</option>
                    <option value="2026">2026</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Arrival Month:</label>
                <select name="arrival_date_month" required>
                    <option value="">Select Month</option>
                    <option value="January">January</option>
                    <option value="February">February</option>
                    <option value="March">March</option>
                    <option value="April">April</option>
                    <option value="May">May</option>
                    <option value="June">June</option>
                    <option value="July">July</option>
                    <option value="August">August</option>
                    <option value="September">September</option>
                    <option value="October">October</option>
                    <option value="November">November</option>
                    <option value="December">December</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Week Number:</label>
                <input type="number" name="arrival_date_week_number" required min="1" max="53">
            </div>
            
            <div class="form-group">
                <label>Day of Month:</label>
                <input type="number" name="arrival_date_day_of_month" required min="1" max="31">
            </div>
            
            <div class="form-group">
                <label>Weekend Nights:</label>
                <input type="number" name="stays_in_weekend_nights" required min="0" max="19">
            </div>
            
            <div class="form-group">
                <label>Week Nights:</label>
                <input type="number" name="stays_in_week_nights" required min="0" max="50">
            </div>
            
            <div class="form-group">
                <label>Adults:</label>
                <input type="number" name="adults" required min="1" max="55">
            </div>
            
            <div class="form-group">
                <label>Children:</label>
                <input type="number" name="children" value="0" min="0" max="10">
            </div>
            
            <div class="form-group">
                <label>Babies:</label>
                <input type="number" name="babies" value="0" min="0" max="10">
            </div>
            
            <div class="form-group">
                <label>Meal Plan:</label>
                <select name="meal" required>
                    <option value="">Select Meal Plan</option>
                    <option value="BB">Bed & Breakfast</option>
                    <option value="HB">Half Board</option>
                    <option value="FB">Full Board</option>
                    <option value="SC">Self Catering</option>
                    <option value="Undefined">Undefined</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Market Segment:</label>
                <select name="market_segment" required>
                    <option value="">Select Market Segment</option>
                    <option value="Online TA">Online Travel Agent</option>
                    <option value="Offline TA/TO">Offline TA/Tour Operator</option>
                    <option value="Direct">Direct</option>
                    <option value="Corporate">Corporate</option>
                    <option value="Groups">Groups</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Distribution Channel:</label>
                <select name="distribution_channel" required>
                    <option value="">Select Distribution Channel</option>
                    <option value="TA/TO">Travel Agent/Tour Operator</option>
                    <option value="Direct">Direct</option>
                    <option value="Corporate">Corporate</option>
                    <option value="GDS">Global Distribution System</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Is Repeated Guest:</label>
                <select name="is_repeated_guest" required>
                    <option value="0">No</option>
                    <option value="1">Yes</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Previous Cancellations:</label>
                <input type="number" name="previous_cancellations" value="0" min="0" max="26">
            </div>
            
            <div class="form-group">
                <label>Previous Bookings Not Canceled:</label>
                <input type="number" name="previous_bookings_not_canceled" value="0" min="0" max="72">
            </div>
            
            <div class="form-group">
                <label>Reserved Room Type:</label>
                <select name="reserved_room_type" required>
                    <option value="">Select Room Type</option>
                    <option value="A">A</option>
                    <option value="B">B</option>
                    <option value="C">C</option>
                    <option value="D">D</option>
                    <option value="E">E</option>
                    <option value="F">F</option>
                    <option value="G">G</option>
                    <option value="H">H</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Assigned Room Type:</label>
                <select name="assigned_room_type" required>
                    <option value="">Select Room Type</option>
                    <option value="A">A</option>
                    <option value="B">B</option>
                    <option value="C">C</option>
                    <option value="D">D</option>
                    <option value="E">E</option>
                    <option value="F">F</option>
                    <option value="G">G</option>
                    <option value="H">H</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Booking Changes:</label>
                <input type="number" name="booking_changes" value="0" min="0" max="21">
            </div>
            
            <div class="form-group">
                <label>Deposit Type:</label>
                <select name="deposit_type" required>
                    <option value="">Select Deposit Type</option>
                    <option value="No Deposit">No Deposit</option>
                    <option value="Non Refund">Non Refundable</option>
                    <option value="Refundable">Refundable</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Days in Waiting List:</label>
                <input type="number" name="days_in_waiting_list" value="0" min="0" max="391">
            </div>
            
            <div class="form-group">
                <label>Customer Type:</label>
                <select name="customer_type" required>
                    <option value="">Select Customer Type</option>
                    <option value="Transient">Transient</option>
                    <option value="Contract">Contract</option>
                    <option value="Transient-Party">Transient-Party</option>
                    <option value="Group">Group</option>
                </select>
            </div>
            
            <div class="form-group">
                <label>Average Daily Rate (ADR):</label>
                <input type="number" name="adr" required min="0" max="5400" step="0.01">
            </div>
            
            <div class="form-group">
                <label>Required Car Parking Spaces:</label>
                <input type="number" name="required_car_parking_spaces" value="0" min="0" max="8">
            </div>
            
            <div class="form-group">
                <label>Total Special Requests:</label>
                <input type="number" name="total_of_special_requests" value="0" min="0" max="5">
            </div>
            
            <button type="submit">Predict Cancellation Risk</button>
        </form>
        
        <div id="result"></div>
    </div>

    <script>
        document.getElementById('predictionForm').addEventListener('submit', function(e) {
            e.preventDefault();
            
            const formData = new FormData(this);
            const data = {};
            for (let [key, value] = formData.entries()) {
                data[key] = value;
            }
            
            fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(data)
            })
            .then(response => response.json())
            .then(result => {
                displayResult(result);
            })
            .catch(error => {
                console.error('Error:', error);
                document.getElementById('result').innerHTML = '<div class="result high-risk">Error occurred during prediction</div>';
            });
        });
        
        function displayResult(result) {
            const resultDiv = document.getElementById('result');
            let riskClass = 'low-risk';
            if (result.risk_category === 'High Risk') riskClass = 'high-risk';
            else if (result.risk_category === 'Medium Risk') riskClass = 'medium-risk';
            
            resultDiv.innerHTML = `
                <div class="result ${riskClass}">
                    <h3>Prediction Result</h3>
                    <p><strong>Cancellation Probability:</strong> ${(result.probability * 100).toFixed(1)}%</p>
                    <p><strong>Risk Category:</strong> ${result.risk_category}</p>
                    <p><strong>Prediction:</strong> ${result.prediction === 1 ? 'Likely to Cancel' : 'Likely to Complete'}</p>
                    <p><strong>Recommendation:</strong> ${result.recommendation}</p>
                </div>
            `;
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    """Render the prediction form"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    """Make cancellation prediction"""
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get JSON data
        data = request.json
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Convert string numbers to appropriate types
        numeric_fields = [
            'lead_time', 'arrival_date_year', 'arrival_date_week_number', 
            'arrival_date_day_of_month', 'stays_in_weekend_nights', 
            'stays_in_week_nights', 'adults', 'children', 'babies',
            'is_repeated_guest', 'previous_cancellations', 
            'previous_bookings_not_canceled', 'booking_changes',
            'days_in_waiting_list', 'adr', 'required_car_parking_spaces',
            'total_of_special_requests'
        ]
        
        for field in numeric_fields:
            if field in data:
                try:
                    data[field] = float(data[field]) if field == 'adr' else int(data[field])
                except (ValueError, TypeError):
                    return jsonify({'error': f'Invalid value for {field}'}), 400
        
        # Validate input
        validate_input(data)
        
        # Make prediction
        prediction, probability = make_prediction(model, data, threshold=0.558)  # Optimized threshold from analysis
        
        # Get risk category
        risk_category = get_risk_score(probability[0])
        
        # Generate recommendation
        recommendation = generate_recommendation(probability[0], data)
        
        # Log prediction
        logger.info(f"Prediction made: probability={probability[0]:.3f}, prediction={prediction[0]}")
        
        return jsonify({
            'prediction': int(prediction[0]),
            'probability': float(probability[0]),
            'risk_category': risk_category,
            'recommendation': recommendation,
            'model_version': 'XGBoost_v1.0',
            'timestamp': datetime.now().isoformat()
        })
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': 'Internal server error'}), 500

def generate_recommendation(probability, booking_data):
    """Generate actionable recommendations based on risk probability"""
    if probability < 0.3:
        return "Low risk booking. Standard processing recommended."
    elif probability < 0.6:
        return "Medium risk. Consider: confirmation email, flexible cancellation terms, or loyalty program enrollment."
    else:
        recommendations = []
        
        # High lead time recommendation
        if int(booking_data.get('lead_time', 0)) > 100:
            recommendations.append("long advance booking")
        
        # No deposit recommendation
        if booking_data.get('deposit_type') == 'No Deposit':
            recommendations.append("require deposit")
        
        # High ADR recommendation  
        if float(booking_data.get('adr', 0)) > 200:
            recommendations.append("consider rate adjustment")
        
        base_rec = "High risk booking. Immediate actions needed"
        if recommendations:
            return f"{base_rec}: {', '.join(recommendations)}."
        return f"{base_rec}. Contact guest for confirmation and consider deposit requirement."

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/model-info')
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_type': 'XGBoost Classifier',
        'version': '1.0',
        'performance': {
            'f1_score': 0.8273,
            'roc_auc': 0.9452,
            'accuracy': 0.8699
        },
        'optimal_threshold': 0.558,
        'feature_count': 44,
        'training_date': '2025-10-06',
        'description': 'Hotel booking cancellation prediction model trained on 119,390 booking records'
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'False').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug)