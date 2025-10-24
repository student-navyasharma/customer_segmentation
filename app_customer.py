import streamlit as st
import pandas as pd
import pickle

# ----------------------------
# Load trained model and scaler
# ----------------------------
model = pickle.load(open("kmeans_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ----------------------------
# Page Setup
# ----------------------------
st.set_page_config(page_title="Customer Segmentation", layout="centered")
st.title("🧠 Customer Segmentation App")
st.write("Predicts which **customer segment** a new user belongs to based on their profile.")

# ----------------------------
# Sidebar Inputs
# ----------------------------
st.sidebar.header("Enter Customer Information")

# Inputs
name = st.sidebar.text_input("Name", "John Doe")
age = st.sidebar.slider("Age", 18, 70, 30)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
education = st.sidebar.selectbox("Education", ["High School", "Bachelor", "Master", "PhD"])
income = st.sidebar.number_input("Annual Income ($)", min_value=10000, max_value=200000, value=50000, step=1000)
country = st.sidebar.selectbox(
    "Country",
    ["Slovenia", "Aruba", "Cyprus", "Palau", "Zambia", "India", "USA", "UK", "Germany", "Canada"]
)
purchase_frequency = st.sidebar.slider("Purchase Frequency (0-1)", 0.0, 1.0, 0.5)
spending = st.sidebar.number_input("Spending ($)", min_value=100.0, max_value=20000.0, value=5000.0, step=100.0)

# ----------------------------
# Convert categorical to numeric using same LabelEncoder order
# ----------------------------
# Since you used LabelEncoder (fit on data automatically),
# we must mimic that encoding pattern manually.
# For real deployment, you'd save the encoders too.

gender_map = {"Female": 0, "Male": 1}
education_map = {"High School": 0, "Bachelor": 1, "Master": 2, "PhD": 3}

# Country encoding — alphabetical order (as LabelEncoder does)
countries = sorted(["Slovenia", "Aruba", "Cyprus", "Palau", "Zambia", "India", "USA", "UK", "Germany", "Canada"])
country_map = {country_name: i for i, country_name in enumerate(countries)}

# Apply mappings
gender_val = gender_map[gender]
education_val = education_map[education]
country_val = country_map[country]

# ----------------------------
# Prepare DataFrame for prediction
# ----------------------------
input_data = pd.DataFrame({
    'name': [0],  # dummy encoded column (was label encoded before)
    'age': [age],
    'gender': [gender_val],
    'education': [education_val],
    'income': [income],
    'country': [country_val],
    'purchase_frequency': [purchase_frequency],
    'spending': [spending]
})

# ----------------------------
# Scale data and predict
# ----------------------------
scaled_input = scaler.transform(input_data)

if st.sidebar.button("Predict Segment"):
    cluster = model.predict(scaled_input)[0]
    st.success(f"🧩 The customer belongs to **Cluster {cluster}**")

    st.write("### Input Summary")
    st.dataframe(input_data)

    # Optional: Add cluster insights
    if cluster == 0:
        st.info("🟢 Cluster 0: Moderate income, moderate spending group.")
    elif cluster == 1:
        st.info("🟡 Cluster 1: High income, high spending group.")
    elif cluster == 2:
        st.info("🔵 Cluster 2: Low spending group.")
    else:
        st.info("🔴 Cluster 3: Very high spending and income customers.")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit and K-Means Clustering")
