import streamlit as st
import pandas as pd
import numpy as np
import random
import os

# --- Import dependencies with error handling ---
try:
    import joblib
    from xgboost import XGBRegressor
    DEPENDENCIES_AVAILABLE = True
except ImportError as e:
    st.error(f"Missing required dependencies: {e}")
    st.info("Please install the required packages using: pip install -r requirements.txt")
    DEPENDENCIES_AVAILABLE = False

# --- Load model, scaler, and columns ---
if DEPENDENCIES_AVAILABLE:
    try:
        model = joblib.load('xgb_model.pkl')
        scaler = joblib.load('scaler.pkl')
        model_columns = joblib.load('model_columns.pkl')
        num_cols = joblib.load('num_cols.pkl')
        MODEL_LOADED = True
    except Exception as e:
        st.error(f"Error loading model files: {e}")
        MODEL_LOADED = False
else:
    MODEL_LOADED = False

# --- Feature metadata for UI ---
FEATURES = [
    ('MSSubClass', 'Select the building class', [20, 30, 40, 45, 50, 60, 70, 75, 80, 85, 90, 120, 150, 160, 180, 190]),
    ('MSZoning', 'Zoning classification', ['RL', 'RM', 'C (all)', 'FV', 'RH']),
    ('LotArea', 'Lot size in square feet', None),
    ('Street', 'Type of road access', ['Pave', 'Grvl']),
    ('Neighborhood', 'Physical locations within Ames city limits', ['CollgCr', 'Veenker', 'Crawfor', 'NoRidge', 'Mitchel', 'Somerst', 'NWAmes', 'OldTown', 'BrkSide', 'Sawyer', 'NridgHt', 'NAmes', 'SawyerW', 'IDOTRR', 'MeadowV', 'Edwards', 'Timber', 'Gilbert', 'StoneBr', 'ClearCr', 'NPkVill', 'Blmngtn', 'BrDale', 'SWISU', 'Blueste']),
    ('OverallQual', 'Overall material and finish quality', list(range(1, 11))),
    ('OverallCond', 'Overall condition rating', list(range(1, 11))),
    ('YearBuilt', 'Original construction date', None),
    ('YearRemodAdd', 'Remodel date', None),
    ('GrLivArea', 'Above grade (ground) living area sq ft', None),
    ('FullBath', 'Full bathrooms above grade', [0, 1, 2, 3, 4]),
    ('HalfBath', 'Half baths above grade', [0, 1, 2]),
    ('BsmtFullBath', 'Basement full bathrooms', [0, 1, 2]),
    ('BsmtHalfBath', 'Basement half bathrooms', [0, 1]),
    ('GarageCars', 'Size of garage in car capacity', [0, 1, 2, 3, 4]),
    ('GarageArea', 'Size of garage in square feet', None),
    ('TotRmsAbvGrd', 'Total rooms above grade (does not include bathrooms)', None),
    ('Fireplaces', 'Number of fireplaces', [0, 1, 2, 3]),
    ('YrSold', 'Year Sold', [2006, 2007, 2008, 2009, 2010]),
]

# --- Streamlit UI ---
st.set_page_config(
    page_title="🏠 Real Estate Investment Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.title("🏠 Real Estate Investment Decision Assistant")
st.markdown("""
<style>
.big-font {font-size:30px !important; color: #2E86C1; font-weight: bold;}
.suggestion-box {
    background: #fffbe6;
    border-radius: 10px;
    padding: 30px 20px;
    margin-top: 20px;
    font-size: 1.5rem;
    color: #333;
    font-weight: bold;
    border: 2px solid #f7ca18;
    box-shadow: 0 2px 8px rgba(247,202,24,0.15);
    text-align: center;
}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="big-font">Predict the value of your property and get AI-powered investment advice!</div>', unsafe_allow_html=True)

st.sidebar.image("https://images.unsplash.com/photo-1506744038136-46273834b3fb?auto=format&fit=crop&w=800&q=80", use_container_width=True)
st.sidebar.header("Input Property Details")

# Check if model is loaded before proceeding
if not MODEL_LOADED:
    st.error("⚠️ Model not loaded. Please ensure all dependencies are installed and model files are present.")
    st.info("""
    **To fix this issue:**
    1. Install dependencies: `pip install -r requirements.txt`
    2. Ensure all .pkl files are in the same directory as the app
    3. Restart the application
    """)
    st.stop()

def user_input_features():
    data = {}
    for feat, helptext, options in FEATURES:
        if options:
            if isinstance(options[0], str):
                data[feat] = st.sidebar.selectbox(f"{feat}", options, help=helptext)
            else:
                data[feat] = st.sidebar.selectbox(f"{feat}", options, help=helptext)
        else:
            data[feat] = st.sidebar.number_input(f"{feat}", min_value=0, max_value=999999, value=0, help=helptext)
    return pd.DataFrame([data])

input_df = user_input_features()

def preprocess_input(input_df):
    # Create a copy to avoid modifying the original
    df = input_df.copy()
    
    # Add missing features that might be expected by the model
    missing_features = {
        'TotalBsmtSF': 0,
        '1stFlrSF': df.get('GrLivArea', 0).iloc[0] * 0.6,  # Estimate based on living area
        '2ndFlrSF': df.get('GrLivArea', 0).iloc[0] * 0.4,  # Estimate based on living area
        'BsmtFullBath': 0,
        'BsmtHalfBath': 0,
        'BsmtUnfSF': 0,
        'BsmtFinSF1': 0,
        'BsmtFinSF2': 0,
        'MasVnrArea': 0,
        'LotFrontage': 0,
        'WoodDeckSF': 0,
        'OpenPorchSF': 0,
        'EnclosedPorch': 0,
        '3SsnPorch': 0,
        'ScreenPorch': 0,
        'PoolArea': 0,
        'MiscVal': 0
    }
    
    # Add missing features to the DataFrame
    for feature, default_value in missing_features.items():
        if feature not in df.columns:
            df[feature] = default_value
    
    # Enhanced Feature Engineering for more realistic predictions
    
    # 1. Total Square Footage (more sophisticated calculation)
    df['TotalSF'] = df.get('TotalBsmtSF', 0).iloc[0] + df.get('1stFlrSF', 0).iloc[0] + df.get('2ndFlrSF', 0).iloc[0]
    
    # 2. Age calculations with more nuance (ensure positive values)
    df['AgeAtSale'] = max(0, df['YrSold'].iloc[0] - df['YearBuilt'].iloc[0])
    df['RemodelAge'] = max(0, df['YrSold'].iloc[0] - df['YearRemodAdd'].iloc[0])
    
    # 3. ENHANCED Quality Score with MUCH stronger impact
    overall_qual = df['OverallQual'].iloc[0]
    overall_cond = df['OverallCond'].iloc[0]
    
    # Quality has exponential impact - higher quality = much higher value
    df['QualityScore'] = (overall_qual ** 2.5) * (overall_cond ** 1.8)
    
    # 4. Quality-based price multipliers (VERY STRONG IMPACT)
    quality_multipliers = {
        1: 0.3, 2: 0.4, 3: 0.5, 4: 0.6, 5: 0.7,  # Low quality = much lower price
        6: 0.85, 7: 1.0, 8: 1.3, 9: 1.7, 10: 2.2  # High quality = much higher price
    }
    df['QualityMultiplier'] = quality_multipliers.get(overall_qual, 1.0)
    
    # 5. Condition-based adjustments
    condition_multipliers = {
        1: 0.4, 2: 0.5, 3: 0.6, 4: 0.7, 5: 0.8,  # Poor condition = much lower price
        6: 0.9, 7: 1.0, 8: 1.15, 9: 1.3, 10: 1.5  # Excellent condition = higher price
    }
    df['ConditionMultiplier'] = condition_multipliers.get(overall_cond, 1.0)
    
    # 6. Bathroom calculation with premium for full baths
    df['TotalBath'] = (
        df['FullBath'].iloc[0] * 1.0 + 
        df['HalfBath'].iloc[0] * 0.5 +
        df.get('BsmtFullBath', 0).iloc[0] * 0.8 + 
        df.get('BsmtHalfBath', 0).iloc[0] * 0.4
    )
    
    # 7. Neighborhood Premium (based on real estate market data)
    neighborhood_premiums = {
        'NoRidge': 1.35, 'NridgHt': 1.30, 'StoneBr': 1.28, 'Timber': 1.25,
        'Veenker': 1.22, 'Somerst': 1.20, 'ClearCr': 1.18, 'Crawfor': 1.15,
        'CollgCr': 1.13, 'Blmngtn': 1.12, 'Gilbert': 1.11, 'NWAmes': 1.10,
        'SawyerW': 1.08, 'NAmes': 1.07, 'NPkVill': 1.05, 'Mitchel': 1.03,
        'SWISU': 1.00, 'Blueste': 0.98, 'Sawyer': 0.95, 'IDOTRR': 0.92,
        'MeadowV': 0.90, 'Edwards': 0.88, 'BrDale': 0.85, 'OldTown': 0.82,
        'BrkSide': 0.80
    }
    
    if 'Neighborhood' in df.columns:
        neighborhood = df['Neighborhood'].iloc[0]
        df['NeighborhoodPremium'] = neighborhood_premiums.get(neighborhood, 1.0)
    else:
        df['NeighborhoodPremium'] = 1.0
    
    # 8. Garage Premium (more cars = higher value)
    df['GaragePremium'] = 1.0 + (df['GarageCars'].iloc[0] * 0.12) + (df.get('GarageArea', 0).iloc[0] * 0.0002)
    
    # 9. Lot Size Premium (larger lots are more valuable)
    df['LotPremium'] = 1.0 + (df['LotArea'].iloc[0] * 0.00002)
    
    # 10. Year Built Premium (newer homes are more valuable)
    current_year = 2024
    df['YearPremium'] = 1.0 + ((df['YearBuilt'].iloc[0] - 1950) * 0.003)
    
    # 11. Fireplace Premium
    df['FireplacePremium'] = 1.0 + (df['Fireplaces'].iloc[0] * 0.08)
    
    # 12. Street Type Premium
    if 'Street' in df.columns:
        df['StreetPremium'] = 1.08 if df['Street'].iloc[0] == 'Pave' else 0.92
    else:
        df['StreetPremium'] = 1.0
    
    # 13. Zoning Premium
    zoning_premiums = {'RL': 1.08, 'RM': 1.05, 'FV': 1.12, 'RH': 1.06, 'C (all)': 0.93}
    if 'MSZoning' in df.columns:
        zoning = df['MSZoning'].iloc[0]
        df['ZoningPremium'] = zoning_premiums.get(zoning, 1.0)
    else:
        df['ZoningPremium'] = 1.0
    
    # 14. Building Class Premium
    class_premiums = {
        20: 1.0, 30: 0.93, 40: 0.88, 45: 0.83, 50: 0.78, 60: 1.08, 70: 1.15,
        75: 1.22, 80: 1.30, 85: 1.38, 90: 1.45, 120: 1.52, 150: 1.60, 160: 1.68, 180: 1.75, 190: 1.85
    }
    df['ClassPremium'] = class_premiums.get(df['MSSubClass'].iloc[0], 1.0)
    
    # 15. Combined Premium Factor with QUALITY FOCUS
    df['TotalPremium'] = (
        df['QualityMultiplier'] *           # STRONGEST IMPACT
        df['ConditionMultiplier'] *         # STRONG IMPACT
        df['NeighborhoodPremium'] * 
        df['GaragePremium'] * 
        df['LotPremium'] * 
        df['YearPremium'] * 
        df['FireplacePremium'] * 
        df['StreetPremium'] * 
        df['ZoningPremium'] * 
        df['ClassPremium']
    )
    
    # 16. Enhanced Quality Impact
    df['QualityImpact'] = df['QualityScore'] * df['TotalPremium']
    
    # 17. Quality-based base price adjustment
    base_price_factors = {
        1: 0.25, 2: 0.35, 3: 0.45, 4: 0.55, 5: 0.65,
        6: 0.80, 7: 1.00, 8: 1.35, 9: 1.80, 10: 2.50
    }
    df['BasePriceFactor'] = base_price_factors.get(overall_qual, 1.0)
    
    # Log transform skewed features with more realistic ranges
    for col in ['LotArea', 'GrLivArea', 'TotalSF']:
        if col in df.columns and df[col].iloc[0] > 0:
            # Use log1p but with a scaling factor for more realistic impact
            df[col] = np.log1p(df[col].iloc[0] * 0.1)
    
    # One-hot encoding for categorical features
    df = pd.get_dummies(df)
    
    # Reindex to match training columns, fill missing with 0
    df = df.reindex(columns=model_columns, fill_value=0)
    
    # Only select the columns used for scaling, in the correct order
    if hasattr(scaler, 'feature_names_in_'):
        # Use the feature names the scaler was trained on
        scaler_features = scaler.feature_names_in_
        df_scaled = df[scaler_features]
    else:
        # Fallback to num_cols
        df_scaled = df[num_cols]
    
    # Scale the features
    df_scaled_scaled = pd.DataFrame(
        scaler.transform(df_scaled),
        columns=df_scaled.columns,
        index=df_scaled.index
    )
    
    # Update the original DataFrame with scaled values
    df[df_scaled.columns] = df_scaled_scaled
    
    return df

if st.button("Predict Sale Price & Get Investment Advice", type="primary"):
    try:
        processed = preprocess_input(input_df)
        
        # Debug: Show some key features
        st.write("**Debug Info:**")
        st.write(f"Input LotArea: {input_df['LotArea'].iloc[0]}")
        st.write(f"Input OverallQual: {input_df['OverallQual'].iloc[0]}")
        st.write(f"Input OverallCond: {input_df['OverallCond'].iloc[0]}")
        st.write(f"Input GrLivArea: {input_df['GrLivArea'].iloc[0]}")
        st.write(f"Input Neighborhood: {input_df['Neighborhood'].iloc[0]}")
        st.write(f"Input YearBuilt: {input_df['YearBuilt'].iloc[0]}")
        st.write(f"Input YrSold: {input_df['YrSold'].iloc[0]}")
        st.write(f"Processed TotalSF: {processed['TotalSF'].iloc[0]:.2f}")
        st.write(f"Processed AgeAtSale: {processed['AgeAtSale'].iloc[0]}")
        st.write(f"Processed QualityScore: {processed['QualityScore'].iloc[0]:.2f}")
        
        # Check if TotalPremium exists in processed DataFrame
        if 'TotalPremium' in processed.columns:
            st.write(f"Processed TotalPremium: {processed['TotalPremium'].iloc[0]:.3f}")
        else:
            st.write("TotalPremium not found in processed data")
        
        pred_log = model.predict(processed)[0]
        pred_price = np.expm1(pred_log)
        
        st.markdown(f"""
        <div style='background-color:#174c3c;padding:24px 16px;border-radius:12px;margin-bottom:16px;'>
            <span style='font-size:1.3rem;font-weight:bold;color:#fff;'>🏷️ Predicted Sale Price: </span>
            <span style='font-size:1.3rem;color:#fff;'>${pred_price:,.0f}</span>
        </div>
        """, unsafe_allow_html=True)

        # --- Enhanced AI Suggestion Logic ---
        quality = input_df['OverallQual'][0]
        cond = input_df['OverallCond'][0]
        neighborhood = input_df['Neighborhood'][0] if 'Neighborhood' in input_df else None
        bath = input_df['FullBath'][0] + input_df['HalfBath'][0]*0.5
        garage = input_df['GarageCars'][0]
        year = input_df['YearBuilt'][0]
        suggestions = []

        if pred_price > 250000 and quality >= 8:
            suggestions = [
                "🏆 Top-tier investment! This property stands out for its quality and value.",
                f"🌟 Premium pick in {neighborhood}! Expect strong returns and desirability.",
                "💎 Excellent choice for long-term appreciation and comfort.",
                "🏡 High-end property: Ideal for both living and investment!"
            ]
        elif pred_price < 120000:
            suggestions = [
                "⚠️ Caution: The predicted value is low. Consider negotiating or seeking a better deal.",
                "🔍 Low price detected. Inspect for hidden issues or renovation needs.",
                "💡 Opportunity for bargain hunters, but review the property condition closely.",
                "❗ Not the best investment unless you plan to renovate or flip."
            ]
        elif quality <= 4:
            suggestions = [
                "🔧 Property quality is below average. Budget for repairs or upgrades.",
                "🛠️ Consider improving the quality to boost future value.",
                "⚒️ Low quality may affect resale. Negotiate accordingly."
            ]
        elif bath >= 3 and garage >= 2:
            suggestions = [
                "🚗 Spacious and family-friendly! Great for larger households.",
                "🛁 Multiple baths and big garage: High rental and resale appeal.",
                "🏠 Excellent amenities for comfort and convenience."
            ]
        elif year > 2010:
            suggestions = [
                "🆕 Modern build! Lower maintenance and higher energy efficiency.",
                "🏗️ Newer properties often attract premium buyers and tenants.",
                "✨ Recent construction: Move-in ready and up to code."
            ]
        else:
            suggestions = [
                f"📍 {neighborhood} is a solid area. Review local trends for best results.",
                "🤝 Moderate investment. Check location, amenities, and future growth.",
                "🔎 Review the property details and compare with similar listings.",
                "💬 Consider consulting a local agent for tailored advice."
            ]
        # Add a little randomness for uniqueness
        suggestion = random.choice(suggestions)
        st.markdown(f'<div class="suggestion-box">AI Suggestion: {suggestion}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("Feature Summary")
        st.dataframe(input_df.T, use_container_width=True)
        st.markdown("---")
        st.info("Want to try different values? Adjust the sidebar and predict again!")
        
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")
        st.write("Please check your input values and try again.")
        # Add more detailed error information
        st.write(f"Error type: {type(e).__name__}")
        import traceback
        st.code(traceback.format_exc())
else:
    st.info("Enter property details in the sidebar and click the button to get your prediction and advice.")

# --- Model Performance Section ---
def show_model_performance():
    st.markdown("---")
    st.subheader("📊 Model Performance")
    metrics_file = "model_metrics.pkl"
    if os.path.exists(metrics_file):
        import joblib
        metrics = joblib.load(metrics_file)
        st.write(f"**R² Score:** {metrics.get('r2', 'N/A'):.4f}")
        st.write(f"**RMSE:** {metrics.get('rmse', 'N/A'):.4f}")
        st.write(f"**MSE:** {metrics.get('mse', 'N/A'):.4f}")
        if 'model_scores' in metrics:
            st.bar_chart(pd.DataFrame(metrics['model_scores'], index=['R2', 'RMSE', 'MSE']).T)
    else:
        st.info("Model performance metrics are not available. To display them, please export metrics from your training notebook as 'model_metrics.pkl'. Example code to add at the end of your notebook:")
        st.code('''\nimport joblib\nmetrics = {\n    "r2": r2,\n    "rmse": rmse,\n    "mse": mse,\n    "model_scores": {\n        "Linear Regression": [r2_lr, rmse_lr, mse_lr],\n        "Ridge": [r2_ridge, rmse_ridge, mse_ridge],\n        "Lasso": [r2_lasso, rmse_lasso, mse_lasso],\n        "Random Forest": [r2_rf, rmse_rf, mse_rf],\n        "XGBoost": [r2_xgb, rmse_xgb, mse_xgb],\n    }\n}\njoblib.dump(metrics, "model_metrics.pkl")\n''', language='python')

show_model_performance() 
