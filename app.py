import pickle
from flask import Flask, render_template, request
import re
import numpy as np
from flask import redirect, url_for
from flask import request

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("svm_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Clean text function (same as training)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

@app.route("/")
def home():
    return render_template(
        "index.html",
        prediction_text=request.args.get("result"),
        confidence=request.args.get("confidence"),
        note=request.args.get("note"),
        user_input=request.args.get("review", "")
    )

@app.route("/predict", methods=["POST"])
def predict():
    review = request.form["review"]
    
    cleaned = clean_text(review)
    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)
    decision_score = model.decision_function(vector)

    import numpy as np
    confidence = 1 / (1 + np.exp(-decision_score))
    confidence = confidence[0]

    if prediction[0] == 1:
        result = "Genuine Review ✅"
        conf = confidence
    else:
        result = "Fake Review ❌"
        conf = 1 - confidence

    confidence_percent = round(conf * 100, 2)

    # message logic
    if prediction[0] == 1:
        if confidence_percent < 60:
            note = "⚠️ Not very confident this is genuine"
        elif confidence_percent < 80:
            note = "👍 Fairly confident this is genuine"
        else:
            note = "🔥 Highly confident this is genuine"
    else:
        if confidence_percent < 60:
            note = "⚠️ Not very confident this is fake"
        elif confidence_percent < 80:
            note = "👍 Fairly confident this is fake"
        else:
            note = "🔥 Highly confident this is fake"

    # 👉 Store in URL (temporary)
    return redirect(url_for(
        "home",
        result=result,
        confidence=confidence_percent,
        note=note,
        review=review
    ))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)