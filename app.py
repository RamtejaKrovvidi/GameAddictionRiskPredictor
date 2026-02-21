import streamlit as st
import pickle
import pandas as pd

# Load transformer and model
with open("transformer.pkl", "rb") as f:
    transformer = pickle.load(f)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Gaming Addiction Risk Predictor")
st.write("Fill the details below to predict addiction risk level.")

# -----------------------------
# Get categorical information
# -----------------------------

feature_names = transformer.feature_names_in_

cat_transformer = transformer.named_transformers_['cat']
cat_indices = transformer.transformers_[1][2]

categorical_columns = [feature_names[i] for i in cat_indices]
categorical_values = dict(zip(categorical_columns, cat_transformer.categories_))

# -----------------------------
# User Inputs
# -----------------------------

input_data = {}

for col in feature_names:
    if col in categorical_columns:
        input_data[col] = st.selectbox(col, list(categorical_values[col]))
    else:
        input_data[col] = st.number_input(col, value=0.0)

# -----------------------------
# Prediction
# -----------------------------

if st.button("Predict"):

    input_df = pd.DataFrame([input_data])

    transformed_data = transformer.transform(input_df)

    prediction = model.predict(transformed_data)

    st.success("Predicted Gaming Addiction Risk Level: " + str(prediction[0]))