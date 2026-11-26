import numpy as np
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

st.write(''' # Predicción del estado físico ''')
st.image("fitness.jfif", caption="Predicción del estado físico de una persona.")
st.header('Datos de evaluación')

def user_input_features():

  Edad = st.number_input('Edad:', min_value=0, max_value=100, value=20, step=1)
  Altura = st.number_input('Altura en cm:', min_value=100, max_value=220, value=170, step=1)
  Peso = st.number_input('Peso en kg:', min_value=30, max_value=250, value=70, step=1)
  Frecuencia = st.number_input('Frecuencia cardiaca:', min_value=30.0, max_value=150.0, value=70.0)
  Presion = st.number_input('Presión arterial:', min_value=70.0, max_value=200.0, value=120.0)
  Sueno = st.number_input('Horas de sueño:', min_value=0.0, max_value=12.0, value=7.0)
  Nutricion = st.number_input('Calidad nutricional:', min_value=0.0, max_value=10.0, value=5.0)
  Actividad = st.number_input('Índice de actividad:', min_value=1.0, max_value=5.0, value=3.0)
  Fuma = st.number_input('Fuma (No = 0, Sí = 1):', min_value=0, max_value=1, value=0, step=1)
  Genero = st.number_input('Género (Mujer = 0, Hombre = 1):', min_value=0, max_value=1, value=0, step=1)

  user_input_data = {'age': Edad,
                     'height_cm': Altura,
                     'weight_kg': Peso,
                     'heart_rate': Frecuencia,
                     'blood_pressure': Presion,
                     'sleep_hours': Sueno,
                     'nutrition_quality': Nutricion,
                     'activity_index': Actividad,
                     'smokes': Fuma,
                     'gender': Genero}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

fitness = pd.read_csv('Fitness2.csv')

X = fitness.drop(columns='is_fit')
Y = fitness['is_fit']

classifier = DecisionTreeClassifier(max_depth=5, criterion='gini', min_samples_leaf=10, max_features=5, random_state=0)

classifier.fit(X, Y)

prediction = classifier.predict(df)

st.subheader('Predicción')

if prediction == 0:
  st.write('La persona no está en forma')
elif prediction == 1:
  st.write('La persona está en forma')
else:
  st.write('Sin predicción')
