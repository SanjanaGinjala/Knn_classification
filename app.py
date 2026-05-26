import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# ---------------------------------
# Title
# ---------------------------------

st.title("🎓 KNN Classifier with Hyperparameter Tuning")

st.write("Student Pass/Fail Prediction using KNN")

# ---------------------------------
# Dataset
# ---------------------------------

data = {
    'StudyHours': [1,2,3,4,5,6,7,8,2,5,6,7,8,9],
    'Attendance': [50,55,60,65,70,75,80,90,58,85,77,82,91,95],
    'Result': ['Fail','Fail','Fail','Pass','Pass','Pass',
               'Pass','Pass','Fail','Pass','Pass','Pass',
               'Pass','Pass']
}

df = pd.DataFrame(data)

st.subheader("Dataset")
st.dataframe(df)

# ---------------------------------
# Features and Target
# ---------------------------------

X = df[['StudyHours', 'Attendance']]
y = df['Result']

# ---------------------------------
# Split Data
# ---------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------
# Hyperparameter Selection
# ---------------------------------

st.sidebar.header("Hyperparameters")

k = st.sidebar.slider(
    "Select K Value",
    min_value=1,
    max_value=10,
    value=3
)

metric = st.sidebar.selectbox(
    "Distance Metric",
    ['euclidean', 'manhattan', 'minkowski']
)

weights = st.sidebar.selectbox(
    "Weights",
    ['uniform', 'distance']
)

# ---------------------------------
# Model
# ---------------------------------

model = KNeighborsClassifier(
    n_neighbors=k,
    metric=metric,
    weights=weights
)

model.fit(X_train, y_train)

# ---------------------------------
# Accuracy
# ---------------------------------

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)

st.subheader("Model Accuracy")
st.success(f"Accuracy: {acc:.2f}")

# ---------------------------------
# User Input
# ---------------------------------

st.subheader("Predict Student Result")

hours = st.slider("Study Hours", 1, 10)

attendance = st.slider("Attendance %", 40, 100)

# ---------------------------------
# Prediction
# ---------------------------------

if st.button("Predict"):

    prediction = model.predict([[hours, attendance]])

    st.success(f"Prediction: {prediction[0]}")

# ---------------------------------
# Accuracy Comparison Graph
# ---------------------------------

st.subheader("Accuracy for Different K Values")

k_values = []
accuracies = []

for i in range(1, 11):

    temp_model = KNeighborsClassifier(n_neighbors=i)

    temp_model.fit(X_train, y_train)

    temp_pred = temp_model.predict(X_test)

    temp_acc = accuracy_score(y_test, temp_pred)

    k_values.append(i)
    accuracies.append(temp_acc)

fig, ax = plt.subplots()

ax.plot(k_values, accuracies, marker='o')

ax.set_xlabel("K Value")
ax.set_ylabel("Accuracy")
ax.set_title("K vs Accuracy")

st.pyplot(fig)