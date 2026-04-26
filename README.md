# Fake Job Detection Web App

This project turns your fine-tuned Hugging Face BERT classifier into a local Flask demo for fake job detection.

## Features

- Single job-post analysis with label and confidence scores
- Sample demo inputs for review presentations
- Recent prediction history on the dashboard
- Presentation notes built into the interface

## Expected structure

```text
fake_job_project/
├── app.py
├── requirements.txt
├── my_trained_model/
├── static/
│   └── style.css
└── templates/
    └── index.html
```

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

Open `http://localhost:8000`.

## Demo flow

Use one realistic posting and one suspicious posting in the interface to explain how the model distinguishes normal recruitment language from scam-like language.
