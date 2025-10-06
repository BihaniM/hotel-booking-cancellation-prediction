# deployment/model_utils.py
import pandas as pd
import numpy as np
import pickle
import warnings
from sklearn.preprocessing import StandardScaler, LabelEncoder
warnings.filterwarnings('ignore')

def load_model():
    """Load the trained XGBoost model"""
    try:
        with open('models/xgboost_model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        raise FileNotFoundError("Model file not found. Please ensure xgboost_model.pkl exists in the models directory.")

def load_preprocessing_artifacts():
    """Load preprocessing components"""
    try:
        with open('models/preprocessing_artifacts.pkl', 'rb') as f:
            artifacts = pickle.load(f)
            return artifacts['scaler'], artifacts['label_encoders'], artifacts['feature_names']
    except FileNotFoundError:
        raise FileNotFoundError("Preprocessing artifacts not found.")

def create_engineered_features(df):
    """Create the same engineered features used in training"""
    df_eng = df.copy()
    
    # Handle missing values with domain logic
    df_eng['children'] = df_eng['children'].fillna(0)
    df_eng['agent'] = df_eng['agent'].fillna('UNKNOWN')
    df_eng['company'] = df_eng['company'].fillna('UNKNOWN')
    df_eng['country'] = df_eng['country'].fillna('UNKNOWN')
    
    # Create missingness indicators
    df_eng['agent_was_missing'] = df_eng['agent'].eq('UNKNOWN').astype(int)
    df_eng['company_was_missing'] = df_eng['company'].eq('UNKNOWN').astype(int)
    df_eng['country_was_missing'] = df_eng['country'].eq('UNKNOWN').astype(int)
    
    # Feature 1: Booking Pressure Index
    segment_cancel_rates = {
        'Online TA': 0.42, 'Offline TA/TO': 0.24, 'Direct': 0.31, 
        'Corporate': 0.13, 'Groups': 0.29, 'Complementary': 0.36
    }
    df_eng['segment_risk_weight'] = df_eng['market_segment'].map(segment_cancel_rates).fillna(0.35)
    df_eng['booking_pressure_index'] = (
        df_eng['lead_time'] / (df_eng['days_in_waiting_list'] + 1) * 
        (1 - df_eng['segment_risk_weight'])
    )
    
    # Feature 2: Revenue Optimization Score
    df_eng['total_nights'] = df_eng['stays_in_week_nights'] + df_eng['stays_in_weekend_nights']
    df_eng['total_revenue'] = df_eng['adr'] * df_eng['total_nights']
    monthly_adr = {
        'January': 100, 'February': 105, 'March': 110, 'April': 115, 'May': 120, 'June': 125,
        'July': 130, 'August': 135, 'September': 120, 'October': 110, 'November': 100, 'December': 105
    }
    df_eng['monthly_adr_benchmark'] = df_eng['arrival_date_month'].map(monthly_adr)
    df_eng['service_complexity_factor'] = 1 + (df_eng['total_of_special_requests'] * 0.2)
    df_eng['revenue_optimization_score'] = (
        df_eng['total_revenue'] / (df_eng['monthly_adr_benchmark'] * df_eng['service_complexity_factor'])
    )
    
    # Feature 3: Guest Loyalty Indicator
    df_eng['total_previous_bookings'] = (
        df_eng['previous_cancellations'] + df_eng['previous_bookings_not_canceled']
    )
    df_eng['historical_reliability'] = np.where(
        df_eng['total_previous_bookings'] > 0,
        df_eng['previous_bookings_not_canceled'] / df_eng['total_previous_bookings'],
        0.5
    )
    df_eng['repeat_guest_bonus'] = df_eng['is_repeated_guest'] * 0.3
    
    # Country market stability (simplified version)
    country_stability = {'PRT': 0.8, 'GBR': 0.75, 'FRA': 0.7, 'ESP': 0.65, 'DEU': 0.6}
    df_eng['market_stability_score'] = df_eng['country'].map(country_stability).fillna(0.5)
    
    df_eng['guest_loyalty_indicator'] = (
        df_eng['historical_reliability'] * 0.5 + 
        df_eng['repeat_guest_bonus'] * 0.3 + 
        df_eng['market_stability_score'] * 0.2
    )
    
    # Feature 4: Cyclical temporal features
    month_mapping = {
        'January': 1, 'February': 2, 'March': 3, 'April': 4, 'May': 5, 'June': 6,
        'July': 7, 'August': 8, 'September': 9, 'October': 10, 'November': 11, 'December': 12
    }
    df_eng['arrival_month_num'] = df_eng['arrival_date_month'].map(month_mapping)
    df_eng['month_sin'] = np.sin(2 * np.pi * df_eng['arrival_month_num'] / 12)
    df_eng['month_cos'] = np.cos(2 * np.pi * df_eng['arrival_month_num'] / 12)
    df_eng['week_sin'] = np.sin(2 * np.pi * df_eng['arrival_date_week_number'] / 52)
    df_eng['week_cos'] = np.cos(2 * np.pi * df_eng['arrival_date_week_number'] / 52)
    df_eng['day_sin'] = np.sin(2 * np.pi * df_eng['arrival_date_day_of_month'] / 31)
    df_eng['day_cos'] = np.cos(2 * np.pi * df_eng['arrival_date_day_of_month'] / 31)
    
    return df_eng

def encode_categorical_features(df, label_encoders):
    """Apply the same categorical encoding used in training"""
    df_encoded = df.copy()
    
    # Label encoding for ordinal features
    ordinal_features = ['hotel', 'meal', 'deposit_type', 'customer_type']
    for feature in ordinal_features:
        if feature in df_encoded.columns and feature in label_encoders:
            le = label_encoders[feature]
            df_encoded[f'{feature}_encoded'] = le.transform(df_encoded[feature].astype(str))
    
    # One-hot encoding for nominal features (top categories)
    nominal_features = ['market_segment', 'distribution_channel']
    for feature in nominal_features:
        if feature in df_encoded.columns:
            # Keep top 5 categories, group others as 'OTHER'
            top_categories = ['Online TA', 'Offline TA/TO', 'Direct', 'Corporate', 'Groups']
            if feature == 'distribution_channel':
                top_categories = ['TA/TO', 'Direct', 'Corporate', 'GDS', 'Undefined']
            
            df_encoded[f'{feature}_grouped'] = df_encoded[feature].apply(
                lambda x: x if x in top_categories else 'OTHER'
            )
            
            # Create dummy variables
            dummies = pd.get_dummies(df_encoded[f'{feature}_grouped'], prefix=feature)
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
    
    return df_encoded

def preprocess_input(data):
    """Complete preprocessing pipeline for input data"""
    # Ensure data is DataFrame
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = data.copy()
    
    # Create engineered features
    df_eng = create_engineered_features(df)
    
    # Load preprocessing artifacts
    scaler, label_encoders, feature_names = load_preprocessing_artifacts()
    
    # Apply categorical encoding
    df_encoded = encode_categorical_features(df_eng, label_encoders)
    
    # Select and order features as used in training
    model_features = [
        'lead_time', 'arrival_date_year', 'arrival_date_week_number', 'arrival_date_day_of_month',
        'stays_in_weekend_nights', 'stays_in_week_nights', 'adults', 'children', 'babies',
        'is_repeated_guest', 'previous_cancellations', 'previous_bookings_not_canceled',
        'booking_changes', 'agent', 'company', 'days_in_waiting_list', 'adr',
        'required_car_parking_spaces', 'total_of_special_requests',
        'hotel_encoded', 'meal_encoded', 'deposit_type_encoded', 'customer_type_encoded',
        'booking_pressure_index', 'revenue_optimization_score', 'guest_loyalty_indicator',
        'month_sin', 'month_cos', 'week_sin', 'week_cos', 'day_sin', 'day_cos',
        'agent_was_missing', 'company_was_missing', 'country_was_missing'
    ]
    
    # Add one-hot encoded features
    for feature in ['market_segment', 'distribution_channel']:
        encoded_cols = [col for col in df_encoded.columns if col.startswith(f'{feature}_')]
        model_features.extend(encoded_cols)
    
    # Select available features
    available_features = [f for f in model_features if f in df_encoded.columns]
    X = df_encoded[available_features].copy()
    
    # Handle remaining missing values
    X = X.fillna(X.median())
    
    # Scale features
    X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
    
    return X_scaled

def make_prediction(model, data, threshold=0.5):
    """Make cancellation prediction"""
    # Preprocess input
    X_processed = preprocess_input(data)
    
    # Get predictions
    probabilities = model.predict_proba(X_processed)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    
    return predictions, probabilities

def get_risk_score(probability):
    """Convert probability to risk category"""
    if probability < 0.3:
        return "Low Risk"
    elif probability < 0.6:
        return "Medium Risk"
    else:
        return "High Risk"

def validate_input(data):
    """Validate input data format and required fields"""
    required_fields = [
        'hotel', 'lead_time', 'arrival_date_year', 'arrival_date_month',
        'arrival_date_week_number', 'arrival_date_day_of_month',
        'stays_in_weekend_nights', 'stays_in_week_nights', 'adults',
        'meal', 'market_segment', 'distribution_channel', 'is_repeated_guest',
        'previous_cancellations', 'previous_bookings_not_canceled',
        'reserved_room_type', 'assigned_room_type', 'booking_changes',
        'deposit_type', 'days_in_waiting_list', 'customer_type', 'adr',
        'required_car_parking_spaces', 'total_of_special_requests'
    ]
    
    missing_fields = [field for field in required_fields if field not in data]
    if missing_fields:
        raise ValueError(f"Missing required fields: {missing_fields}")
    
    return True