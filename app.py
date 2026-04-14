import streamlit as st
import pandas as pd
import joblib

model = joblib.load('model/optimized_vgsales_model.pkl')
model_columns = joblib.load('model/model_columns.pkl')
scaler = joblib.load('model/scaler.pkl') 

platform_cols = [col for col in model_columns if 'platform' in col.lower() or 'console' in col.lower()]
genre_cols = [col for col in model_columns if 'genre' in col.lower() or 'category' in col.lower()]

platforms = [col.split('_', 1)[1] for col in platform_cols if '_' in col]
genres = [col.split('_', 1)[1] for col in genre_cols if '_' in col]

st.title("🎮 Video Game Global Sales Predictor")

if not platforms or not genres:
    st.error("Data Mismatch Detected: The app couldn't find the Platform or Genre columns.")
    st.write("Here are the exact columns the AI was trained on:", model_columns)
else:
    st.write("Predict how many millions of copies a game will sell globally.")

    year = st.number_input("Release Year", min_value=1980, max_value=2028, value=2024)
    platform = st.selectbox("Platform", platforms)
    genre = st.selectbox("Genre", genres)

    if st.button("Predict Global Sales"):
        input_df = pd.DataFrame(columns=model_columns)
        input_df.loc[0] = 0 
        
        input_df['Year'] = year
        input_df[['Year']] = scaler.transform(input_df[['Year']])

        platform_col_exact = next((col for col in platform_cols if platform in col), None)
        genre_col_exact = next((col for col in genre_cols if genre in col), None)
        
        if platform_col_exact and platform_col_exact in input_df.columns:
            input_df[platform_col_exact] = 1
        if genre_col_exact and genre_col_exact in input_df.columns:
            input_df[genre_col_exact] = 1
       
        prediction = model.predict(input_df)[0]
        
        st.success(f"Estimated Global Sales: {prediction:,.2f} Million Copies")