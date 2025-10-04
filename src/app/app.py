# src/app/app.py
import argparse
from flask import Flask, render_template, request

# --- add this block (so sibling 'train' becomes importable) ---
import os, sys
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # .../src
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
# --------------------------------------------------------------

from utils.predictor import EmotionPredictor

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=5000)
parser.add_argument("--host", default="127.0.0.1")
args, _ = parser.parse_known_args()

app = Flask(__name__)
predictor = EmotionPredictor()

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result=None, text="")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text", "").strip()
    if not text:
        return render_template("index.html", result=None, text="")
    result = predictor.predict(text, top_k=8)
    return render_template("index.html", result=result, text=text)

if __name__ == "__main__":
    app.run(host=args.host, port=args.port, debug=False)
