from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_path = "./my_trained_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

while True:
    text = input("\nEnter job description (or type 'exit' to quit): ")

    if text.lower() == "exit":
        break

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)

    prediction = torch.argmax(outputs.logits, dim=1).item()

    if prediction == 0:
        print("Prediction: REAL Job ")
    else:
        print("Prediction: FAKE / SPAM Job ")


    