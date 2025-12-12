import streamlit as st
import numpy as np
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
import warnings

# Configure Streamlit Page
st.set_page_config(
    page_title="Heart Disease Predictor (Advanced Responsive)",
    layout="wide", # Use wide layout for better responsiveness
    initial_sidebar_state="collapsed"
)

# Suppress warnings that might appear during prediction
warnings.filterwarnings('ignore')

# --- 1. Load the trained model ---
# The model file name from your notebook is 'Heart Disease Predication.pkl'
try:
    model = joblib.load('Heart Disease Predication.pkl')
except FileNotFoundError:
    st.error("Error: The model file 'Heart Disease Predication.pkl' was not found. Please place it in the same directory.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# --- 2. Define the prediction function ---
def heart_disease_prediction(input_data):
    # Convert the input data to a numpy array and reshape it
    input_data_as_numpy_array = np.asarray(input_data)
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

    # Make the prediction
    prediction = model.predict(input_data_reshaped)

    if prediction[0] == 0:
        return 'The Person does not have a Heart Disease (Normal)'
    else:
        return 'The Person has Heart Disease (Abnormal)'

# --- 3. Streamlit App Layout ---

def main():
    # --- CSS Injection for Advanced Styling and Layout ---
    # This CSS block creates the main container card, styles the buttons, 
    # and customizes the description list icons and colors.
    st.markdown(
        """
        <style>
        /* Center the entire application content */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        /* Main Card Container for the entire Prediction System */
        .main-app-card {
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 8px 20px 0 rgba(0, 0, 0, 0.15); /* Soft, pronounced shadow */
            background-color: white; 
        }
        
        /* Custom styling for the Predict button (Red) */
        .stButton button[kind="primary"] {
            background-color: #F44336; /* Bright Red */
            color: white;
            border: none;
            font-weight: bold;
            transition: background-color 0.3s;
        }
        .stButton button[kind="primary"]:hover {
             background-color: #D32F2F; /* Darker Red on hover */
        }
        
        /* Custom styling for the Clear Form button (Yellow/Warning) */
        .stButton button:not([kind="primary"]) {
            border: 2px solid #FFC107; /* Yellow border */
            color: #FFC107; /* Yellow text */
            background-color: white;
            font-weight: bold;
            transition: background-color 0.3s, color 0.3s;
        }
        .stButton button:not([kind="primary"]):hover {
            background-color: #FFC107; /* Yellow background on hover */
            color: white;
        }

        /* Styling for the Feature Description List Card */
        .description-card {
            background-color: #F8F8FF; /* Light Lavender/Blue background for description */
            padding: 20px;
            border-radius: 10px;
            height: 100%; /* Ensures it fills vertical space */
            box-shadow: inset 0 0 10px rgba(0, 0, 0, 0.05);
        }
        .description-list {
            list-style: none;
            padding-left: 0;
        }
        .description-list li {
            margin-bottom: 12px;
            display: flex;
            align-items: flex-start;
        }
        .description-icon-box {
            color: #6A5ACD; /* Purple checkmark icon color */
            margin-right: 10px;
            font-size: 1.1em;
            flex-shrink: 0; /* Prevents icon from shrinking */
        }
        </style>
        """, 
        unsafe_allow_html=True
    )
    
    # Wrap the entire content in the custom card container
   # st.markdown('<div class="main-app-card">', unsafe_allow_html=True)
    
    st.title('❤️ Patient Heart Health Analysis')
    st.markdown("Enter the patient's **13 medical features** below to get a real-time prediction.")
    st.markdown("---")


    # --- INPUT/DESCRIPTION LAYOUT: Main Split Section ---
    
    # Use a two-part layout: 2/3rds for inputs, 1/3rd for the description card
    input_and_buttons_col, desc_col = st.columns([2, 1]) 

    
    # --- DESCRIPTION CARD (Right Side) ---
    with desc_col:
        st.markdown('<div class="description-card">', unsafe_allow_html=True)
        st.markdown("#### Feature Details and Interpretation")
        st.markdown(
            """
            <ul class="description-list">
                <li><span class="description-icon-box">✔️</span> <b>Age:</b> Patient's age (years).</li>
                <li><span class="description-icon-box">✔️</span> <b>Sex:</b> Biological sex (1=Male, 0=Female).</li>
                <li><span class="description-icon-box">✔️</span> <b>CP:</b> Chest Pain Type (0-3).</li>
                <li><span class="description-icon-box">✔️</span> <b>Trestbps:</b> Resting Blood Pressure (mm Hg).</li>
                <li><span class="description-icon-box">✔️</span> <b>Chol:</b> Serum Cholesterol (mg/dl).</li>
                <li><span class="description-icon-box">✔️</span> <b>Fbs:</b> Fasting Blood Sugar > 120 mg/dl (1=True).</li>
                <li><span class="description-icon-box">✔️</span> <b>Thalach:</b> Maximum Heart Rate achieved.</li>
                <li><span class="description-icon-box">✔️</span> <b>Exang:</b> Exercise Induced Angina (1=Yes).</li>
                <li><span class="description-icon-box">✔️</span> <b>Oldpeak:</b> ST Depression (ECG indicator).</li>
                <li><span class="description-icon-box">✔️</span> <b>Ca:</b> Number of Major Vessels (0-3).</li>
                <li><span class="description-icon-box">✔️</span> <b>Thal:</b> Thalassemia blood disorder type (0-3).</li>
            </ul>
            """,
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True) # Close the description card div


    # --- INPUTS AND BUTTONS (Left Side) ---
    with input_and_buttons_col:
        # Create two columns *inside* the main input column for vertical layout
        input_col1, input_col2 = st.columns(2)
        
        # --- Column 1 Inputs (Clinical Data) ---
        with input_col1:
            # 1. age: Removed specific default_input value
            age = st.number_input('1. Age (years)', min_value=1, max_value=120, value=55, key='age') 
            
            # 3. cp: Removed specific default_input index
            cp = st.selectbox('3. Chest Pain Type (cp)', options=[0, 1, 2, 3], key='cp')
            
            # 5. chol: Removed specific default_input value
            chol = st.number_input('5. Serum Cholestoral (chol) in mg/dl', min_value=100, max_value=600, value=250, key='chol')
            
            # 7. restecg: Removed specific default_input index
            restecg = st.selectbox('7. Resting ECG Results (restecg)', options=[0, 1, 2], key='restecg')
            
            # 9. exang: Removed specific default_input index
            exang = st.selectbox('9. Exercise Induced Angina (exang)', options=[0, 1], format_func=lambda x: 'Yes (1)' if x == 1 else 'No (0)', key='exang')

            # 11. slope: Removed specific default_input index
            slope = st.selectbox('11. Slope of ST Segment (slope)', options=[0, 1, 2], key='slope')


        # --- Column 2 Inputs (Vitals) ---
        with input_col2:
            # 2. sex: Removed specific default_input index
            sex = st.selectbox('2. Sex', options=[1, 0], format_func=lambda x: 'Male (1)' if x == 1 else 'Female (0)', key='sex')
            
            # 4. trestbps: Removed specific default_input value
            trestbps = st.number_input('4. Resting BP (trestbps) in mm Hg', min_value=80, max_value=200, value=130, key='trestbps')

            # 6. fbs: Removed specific default_input index
            fbs = st.selectbox('6. Fasting Blood Sugar > 120 mg/dl', options=[0, 1], format_func=lambda x: 'True (1)' if x == 1 else 'False (0)', key='fbs')
            
            # 8. thalach: Removed specific default_input value
            thalach = st.number_input('8. Max Heart Rate (thalach)', min_value=60, max_value=220, value=150, key='thalach')

            # 10. oldpeak: Removed specific default_input value
            oldpeak = st.number_input('10. ST Depression (oldpeak)', min_value=0.0, max_value=6.5, value=1.5, step=0.1, key='oldpeak')
            
            # 12. ca: Removed specific default_input index
            ca = st.selectbox('12. Number of Major Vessels (ca)', options=[0, 1, 2, 3], key='ca')

            # 13. thal: Removed specific default_input index
            thal = st.selectbox('13. Thalassemia (thal)', options=[0, 1, 2, 3], key='thal')
            
        
        # --- BUTTONS AND PREDICTION ---
        
        # Horizontal Divider after Inputs
        st.markdown('<div style="margin-top: 15px;"></div>', unsafe_allow_html=True)
        st.markdown("---")

        # Button Columns (aligning them to the left of the main input area)
        button_col1, button_col2, _ = st.columns([1, 1, 4]) 

        # Combine all input features into a tuple
        input_data = (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal)

        result = ''
        
        with button_col1:
            # Yellow 'Clear Form' button
            if st.button('Clear Form', key='clear_button', use_container_width=True):
                st.rerun() 

        with button_col2:
            # Red 'Get Prediction' button
            if st.button('Get Prediction', type="primary", key='predict_button', use_container_width=True):
                with st.spinner('Calculating Heart Disease Risk...'):
                    result = heart_disease_prediction(input_data)

        # --- PREDICTION RESULT ---
        if result:
            st.markdown('<div style="margin-top: 20px;"></div>', unsafe_allow_html=True)
            st.markdown("### 📋 Prediction Result")
            
            if 'not have' in result:
                st.success(f"🎉 **Status:** {result}")
            else:
                st.error(f"🚨 **Status:** {result}")

    # Close the main container div
    st.markdown('</div>', unsafe_allow_html=True) 

# Run the main function
if __name__ == '__main__':
    main()