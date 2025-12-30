from flask import Flask, render_template, request, jsonify
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.text_rank import TextRankSummarizer
from werkzeug.utils import secure_filename
from docx import Document
import PyPDF2
import nltk
import os
import unicodedata
import requests
import csv

from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize

# ---------------- NLTK SETUP ----------------
nltk.download("punkt")
nltk.download("stopwords")

# ---------------- FLASK APP ----------------
app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# TXT, PDF, DOCX, CSV supported
ALLOWED_EXTENSIONS = {"txt", "pdf", "docx", "csv"}
OLLAMA_MODEL = "llama3.2:1b"

# ---------------- FILE CHECK ----------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ---------------- TEXT EXTRACTION ----------------
def extract_text(file):
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    text = ""
    try:
        if filename.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()

        elif filename.endswith(".pdf"):
            with open(filepath, "rb") as pdf:
                reader = PyPDF2.PdfReader(pdf)
                for page in reader.pages:
                    if page.extract_text():
                        text += page.extract_text() + "\n"

        elif filename.endswith(".docx"):
            doc = Document(filepath)
            text = "\n".join(p.text for p in doc.paragraphs)

        elif filename.endswith(".csv"):
            with open(filepath, newline="", encoding="utf-8", errors="ignore") as csvfile:
                reader = csv.reader(csvfile)
                for row in reader:
                    text += " ".join(row) + "\n"

    except Exception as e:
        print("File read error:", e)

    text = unicodedata.normalize("NFKC", text)
    return text.strip()

# ---------------- SUMMARY ----------------
def summarize_text(text, algorithm, level):
    parser = PlaintextParser.from_string(text, Tokenizer("english"))

    if algorithm == "lsa":
        summarizer = LsaSummarizer()
    elif algorithm == "text_rank":
        summarizer = TextRankSummarizer()
    else:
        summarizer = LexRankSummarizer()

    sentence_count = {"short": 3, "medium": 5, "large": 8}.get(level, 5)
    sentences = summarizer(parser.document, sentence_count)
    return " ".join(str(s) for s in sentences)

# ---------------- KEYWORDS ----------------
def extract_keywords(text, top_n=10):
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(text.lower())

    words = [
        w for w in words
        if w.isalpha() and w not in stop_words and len(w) > 3
    ]

    return [w for w, _ in Counter(words).most_common(top_n)]

# ---------------- IMPORTANT POINTS ----------------
def extract_important_points(summary):
    return sent_tokenize(summary)

# ---------------- OLLAMA ASK ----------------
def ask_ollama(question, context_summary):
    context_summary = context_summary[:600]

    prompt = f"""
Answer the question briefly (max 3 bullet points).

Context:
{context_summary}

Question:
{question}
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 120}
            },
            timeout=60
        )

        if response.status_code == 200:
            return response.json().get("response", "").strip()
        return "Error generating answer."

    except Exception:
        return "Model is busy. Please try again."

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/generate_summary", methods=["POST"])
def generate_summary():
    file = request.files.get("file")
    algorithm = request.form.get("algorithm", "lexrank")
    level = request.form.get("level", "medium")

    if not file or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file"}), 400

    text = extract_text(file)
    summary = summarize_text(text, algorithm, level)

    return jsonify({
        "summary": summary,
        "keywords": extract_keywords(text),
        "important_points": extract_important_points(summary)
    })

@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question", "").strip()
    context = request.form.get("context", "").strip()

    answer = ask_ollama(question, context)

    return jsonify({"answer": answer})

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
