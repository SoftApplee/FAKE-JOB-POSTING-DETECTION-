import os
from pathlib import Path

import torch
from flask import Flask, render_template, request
from transformers import AutoModelForSequenceClassification, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", BASE_DIR / "my_trained_model"))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "256"))
MAX_HISTORY = 5

SAMPLE_TEXTS = [
    {
        "title": "Real job example",
        "text": (
            "We are hiring a Software Engineer with 2+ years of experience in "
            "Python, Flask, SQL, and REST APIs. This is a full-time role based "
            "in Bangalore with health benefits and a structured interview process."
        ),
    },
    {
        "title": "Suspicious job example",
        "text": (
            "Earn $5000 weekly from home. No experience required. Immediate joining, "
            "limited seats, and direct WhatsApp selection for shortlisted candidates."
        ),
    },
    {
        "title": "Data analyst example",
        "text": (
            "Looking for a Data Analyst with strong SQL, Excel, and dashboarding skills. "
            "Responsibilities include cleaning data, preparing weekly reports, and working "
            "with cross-functional teams in a hybrid full-time role."
        ),
    },
    {
        "title": "Aggressive ad example",
        "text": (
            "Urgent part-time hiring. Work only 2 hours daily and earn $3000 every week. "
            "No interview, instant selection, and direct Telegram onboarding available now."
        ),
    },
]

app = Flask(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = None
model = None
load_error = None
recent_predictions = []


def load_model():
    global tokenizer, model, load_error

    if tokenizer is not None and model is not None:
        return

    if not MODEL_DIR.exists():
        load_error = (
            f"Model folder not found at {MODEL_DIR}. "
            "Place your trained model there or set MODEL_DIR."
        )
        return

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        model.to(device)
        model.eval()
        load_error = None
    except Exception as exc:
        load_error = f"Failed to load model: {exc}"


def add_history(text: str, result: dict):
    recent_predictions.insert(
        0,
        {
            "text": text[:180] + ("..." if len(text) > 180 else ""),
            "label": result["label"],
            "tone": result["tone"],
        },
    )
    del recent_predictions[MAX_HISTORY:]


def predict_job_posting(text: str) -> dict:
    load_model()

    if load_error:
        raise RuntimeError(load_error)

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)
        probabilities = torch.softmax(outputs.logits, dim=1).squeeze()
        predicted_class = int(torch.argmax(probabilities).item())

    real_score = float(probabilities[0].item())
    fake_score = float(probabilities[1].item())
    dominant_score = fake_score if predicted_class == 1 else real_score

    if predicted_class == 1:
        summary = "Potential scam signals detected"
        recommendation = "Review salary promises, urgency wording, and off-platform contact details."
        tone = "fake"
    else:
        summary = "Posting looks structurally legitimate"
        recommendation = "Still verify the company, recruiter identity, and official application channel."
        tone = "real"

    return {
        "predicted_class": predicted_class,
        "label": "Fake / Spam" if predicted_class == 1 else "Real",
        "real_confidence": round(real_score * 100, 2),
        "fake_confidence": round(fake_score * 100, 2),
        "dominant_confidence": round(dominant_score * 100, 2),
        "summary": summary,
        "recommendation": recommendation,
        "tone": tone,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = load_error
    text = ""

    if request.method == "POST":
        try:
            text = request.form.get("job_text", "").strip()
            if not text:
                error = "Enter a job title, description, or posting text."
            else:
                result = predict_job_posting(text)
                add_history(text, result)
                error = None
        except Exception as exc:
            error = str(exc)

    load_model()
    if load_error and error is None:
        error = load_error

    return render_template(
        "index.html",
        result=result,
        error=error,
        text=text,
        sample_texts=SAMPLE_TEXTS,
        recent_predictions=recent_predictions,
    )


if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=8000, debug=False)
