from flask import Flask, render_template, request
import pickle
import nltk
from textblob import TextBlob
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re

app = Flask(__name__)

# Load model & vectorizer
model = pickle.load(open('fake_review_detector/data and pickle files/best_model.pkl', 'rb'))
vectorizer = pickle.load(open('fake_review_detector/data and pickle files/count_vectorizer.pkl', 'rb'))


# NLTK stopwords
nltk.download('stopwords')
sw = set(stopwords.words('english'))

# Preprocessing function
def text_preprocessing(text):
    txt = TextBlob(text)
    result = txt.correct()
    removed_special_characters = re.sub("[^a-zA-Z]", " ", str(result))
    tokens = removed_special_characters.lower().split()
    stemmer = PorterStemmer()
    cleaned = [token for token in tokens if token not in sw]
    stemmed = [stemmer.stem(token) for token in cleaned]
    return " ".join(stemmed)

# Classification function
def text_classification(text):
    if len(text) < 1:
        return "", ""
    cleaned_review = text_preprocessing(text)
    process = vectorizer.transform([cleaned_review]).toarray()
    prediction = model.predict(process)
    
    if prediction[0] == True:
        return "The review entered is Legitimate.", "success"
    else:
        return "The review entered is Fraudulent.", "error"

# Flask route
@app.route("/", methods=["GET", "POST"])
def home():
    result_text = ""
    result_status = ""
    if request.method == "POST":
        review = request.form.get("review")
        result_text, result_status = text_classification(review)
    return render_template("index.html", result=result_text, status=result_status)

if __name__ == "__main__":
    app.run(debug=True)
