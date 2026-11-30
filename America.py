import numpy as np
import streamlit as st
import pandas as pd

st.write(''' # Predicción de temperatura en ciudades de México ''')

st.image("america.jfif", caption="Predicción de temperatura en ciudades de México.")

st.header('Datos de evaluación')

def user_input_features():

  Mes = st.number_input('Mes:', min_value=1, max_value=12, value=1, step=1)
  Año = st.number_input('Año:', min_value=1823, max_value=2013, value=2013, step=1)
  Ciudad = st.number_input('Ciudad (Acapulco = 0, Acuña = 1, Aguascalientes = 2):',
                           min_value=0, max_value=2, value=0, step=1)

  user_input_data = {'Year': Año,
                     'Month': Mes,
                     'City': Ciudad}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

datos = pd.read_csv('AmericaTemperaturesByCity(1).csv', encoding='latin-1')

datos = datos[datos['Country'] == 'Mexico']

datos = datos.dropna(subset=['AverageTemperature'])

datos['Year'] = pd.to_datetime(datos['dt']).dt.year
datos['Month'] = pd.to_datetime(datos['dt']).dt.month

datos.replace({'City': {'Acapulco':0,
                        'Acuña':1,
                        'Aguascalientes':2}}, inplace=True)

X = datos[['Year','Month','City']]
y = datos['AverageTemperature']

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=2)

LR = LinearRegression()

LR.fit(X_train,y_train)

prediccion = LR.predict(df)

st.subheader('Predicción')

st.write('La temperatura esperada es ', prediccion[0], '°C')
