import numpy as np
import streamlit as st
import pandas as pd

st.write(''' # Predicción de eficiencia energética de una turbina ''')

st.image("energia.jfif", caption="Predicción de eficiencia energética de una turbina eólica.")

st.header('Datos de evaluación')

def user_input_features():

  Velocidad = st.number_input('Velocidad del viento:', min_value=0.0, value=10.0)
  Temperatura = st.number_input('Temperatura ambiente:', value=20.0)
  Presion = st.number_input('Presión atmosférica:', min_value=0.0, value=1000.0)

  user_input_data = {'Velocidad_Viento_ms': Velocidad,
                     'Temperatura_Ambiente_C': Temperatura,
                     'Presion_Atmosferica_hPa': Presion}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

datos = pd.read_csv('Energia2.csv')

X = datos.drop(columns='Eficiencia_Energetica_kWh')
y = datos['Eficiencia_Energetica_kWh']

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=2)

LR = LinearRegression()

LR.fit(X_train, y_train)

prediccion = LR.predict(df)

st.subheader('Predicción')

st.write('La eficiencia energética esperada es ', prediccion[0], 'kWh')
