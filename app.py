from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# Sample dataset
data = {
    "age": [25, 45, 35, 50, 60, 40],
    "cholesterol": [180, 220, 200, 240, 260, 210],
    "bp": [110, 130, 120, 140, 150, 135],
    "target": [0, 1, 0, 1, 1, 0]
}

df = pd.DataFrame(data)

X = df[["age", "cholesterol", "bp"]]
y = df["target"]

model = LogisticRegression()
model.fit(X, y)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    chol = float(request.form["cholesterol"])
    bp = float(request.form["bp"])

    prediction = model.predict([[age, chol, bp]])

    if prediction[0] == 1:
        result = "High Risk of Heart Disease"
    else:
        result = "Low Risk of Heart Disease"

    # Create Graph
    labels = ["Age", "Cholesterol", "Blood Pressure"]
    values = [age, chol, bp]

    plt.bar(labels, values)
    plt.title("Patient Health Data")

    if not os.path.exists("static"):
        os.makedirs("static")

    graph_path = "static/graph.png"
    plt.savefig(graph_path)
    plt.close()

    return render_template("result.html", prediction=result, graph=graph_path)


if __name__ == "__main__":
    app.run(debug=True)