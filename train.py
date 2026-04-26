from pathlib import Path
import time

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from tabulate import tabulate
from transformers import BertForSequenceClassification, BertTokenizer, Trainer, TrainingArguments


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "results"
FIGURE_PATH = OUTPUT_DIR / "confusion_matrix.png"
REPORT_PATH = OUTPUT_DIR / "model_report.txt"
IEEE_REPORT_PATH = OUTPUT_DIR / "ieee_tables.txt"


def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True, max_length=256)


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    acc = accuracy_score(labels, preds)
    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


def evaluate_predictions(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary")
    accuracy = accuracy_score(y_true, y_pred)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def print_and_store(lines):
    report = "\n".join(lines)
    print(report)
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_PATH.write_text(report + "\n")


def build_ieee_report(cm, bert_metrics, baseline_rows, training_time):
    tn, fp, fn, tp = cm.ravel()

    ieee_lines = [
        "TABLE I. CONFUSION MATRIX - BERT ON TEST SET",
        "",
        "|                    | Predicted: Real | Predicted: Fake |",
        "|--------------------|----------------:|----------------:|",
        f"| Actual: Real       | {int(tn)} | {int(fp)} |",
        f"| Actual: Fake       | {int(fn)} | {int(tp)} |",
        f"| Total              | {int(tn + fn)} | {int(fp + tp)} |",
        "",
        "B. Performance Metrics",
        (
            "From the confusion matrix, the following standard evaluation metrics were "
            f"computed. Accuracy = {bert_metrics['accuracy'] * 100:.2f}%. Precision = "
            f"{bert_metrics['precision'] * 100:.2f}%. Recall = {bert_metrics['recall'] * 100:.2f}%. "
            f"F1-Score = {bert_metrics['f1'] * 100:.2f}%."
        ),
        "",
        "TABLE II. BERT MODEL PERFORMANCE METRICS",
        "",
        "| Metric    | Value |",
        "|-----------|------:|",
        f"| Accuracy  | {bert_metrics['accuracy'] * 100:.2f}% |",
        f"| Precision | {bert_metrics['precision'] * 100:.2f}% |",
        f"| Recall    | {bert_metrics['recall'] * 100:.2f}% |",
        f"| F1-Score  | {bert_metrics['f1'] * 100:.2f}% |",
        "",
        "C. Comparison with Baseline Models",
        (
            "To contextualize BERT's performance, three baseline classifiers were trained "
            "on the same train-test split using TF-IDF features: Logistic Regression, "
            "Linear SVM, and Random Forest. Their results are presented below."
        ),
        "",
        "TABLE III. COMPARATIVE MODEL PERFORMANCE",
        "",
        "| Model           | Acc. (%) | Prec. (%) | Recall (%) | F1 (%) |",
        "|-----------------|---------:|----------:|-----------:|-------:|",
    ]

    for row in baseline_rows:
        ieee_lines.append(
            f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} |"
        )

    ieee_lines.append(
        f"| BERT | {bert_metrics['accuracy'] * 100:.2f} | "
        f"{bert_metrics['precision'] * 100:.2f} | "
        f"{bert_metrics['recall'] * 100:.2f} | "
        f"{bert_metrics['f1'] * 100:.2f} |"
    )
    ieee_lines.extend(
        [
            "",
            f"Training Time: {training_time:.2f} seconds",
            f"Confusion Matrix Figure: {FIGURE_PATH}",
        ]
    )

    IEEE_REPORT_PATH.write_text("\n".join(ieee_lines) + "\n")


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load dataset
    df = pd.read_csv(BASE_DIR / "fake_job_postings.csv")
    df = df[["title", "description", "requirements", "fraudulent"]].dropna()
    df["text"] = df["title"] + " " + df["description"] + " " + df["requirements"]

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        df["text"],
        df["fraudulent"],
        test_size=0.2,
        random_state=42,
        stratify=df["fraudulent"],
    )

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    train_dataset = Dataset.from_dict(
        {"text": train_texts.tolist(), "label": train_labels.tolist()}
    ).map(tokenize, batched=True)
    test_dataset = Dataset.from_dict(
        {"text": test_texts.tolist(), "label": test_labels.tolist()}
    ).map(tokenize, batched=True)

    train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir=str(BASE_DIR / "logs"),
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    start_time = time.time()
    trainer.train()
    training_time = time.time() - start_time

    bert_predictions = trainer.predict(test_dataset)
    y_true = bert_predictions.label_ids
    y_pred = bert_predictions.predictions.argmax(-1)

    bert_metrics = evaluate_predictions(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - BERT")
    plt.tight_layout()
    plt.savefig(FIGURE_PATH, dpi=300)
    plt.close()

    # Baseline comparison
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(train_texts)
    X_test_tfidf = vectorizer.transform(test_texts)

    baseline_models = {
        "Logistic Reg.": LogisticRegression(max_iter=1000),
        "SVM (Linear)": LinearSVC(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    baseline_rows = []
    for model_name, baseline_model in baseline_models.items():
        baseline_model.fit(X_train_tfidf, train_labels)
        baseline_pred = baseline_model.predict(X_test_tfidf)
        metrics = evaluate_predictions(test_labels, baseline_pred)
        baseline_rows.append(
            [
                model_name,
                f"{metrics['accuracy'] * 100:.2f}",
                f"{metrics['precision'] * 100:.2f}",
                f"{metrics['recall'] * 100:.2f}",
                f"{metrics['f1'] * 100:.2f}",
            ]
        )

    bert_row = [
        "BERT",
        f"{bert_metrics['accuracy'] * 100:.2f}",
        f"{bert_metrics['precision'] * 100:.2f}",
        f"{bert_metrics['recall'] * 100:.2f}",
        f"{bert_metrics['f1'] * 100:.2f}",
    ]

    report_lines = [
        f"Training Time (seconds): {training_time:.2f}",
        "",
        "TABLE I. CONFUSION MATRIX - BERT ON TEST SET",
        tabulate(
            [
                ["Actual: Real", int(tn), int(fp)],
                ["Actual: Fake", int(fn), int(tp)],
                ["Total", int(tn + fn), int(fp + tp)],
            ],
            headers=["", "Predicted: Real", "Predicted: Fake"],
            tablefmt="grid",
        ),
        "",
        "TABLE II. BERT MODEL PERFORMANCE METRICS",
        tabulate(
            [
                ["Accuracy", f"{bert_metrics['accuracy'] * 100:.2f}%"],
                ["Precision", f"{bert_metrics['precision'] * 100:.2f}%"],
                ["Recall", f"{bert_metrics['recall'] * 100:.2f}%"],
                ["F1-Score", f"{bert_metrics['f1'] * 100:.2f}%"],
            ],
            headers=["Metric", "Value"],
            tablefmt="grid",
        ),
        "",
        "TABLE III. COMPARATIVE MODEL PERFORMANCE",
        tabulate(
            baseline_rows + [bert_row],
            headers=["Model", "Acc. (%)", "Prec. (%)", "Recall (%)", "F1 (%)"],
            tablefmt="grid",
        ),
        "",
        f"Saved confusion matrix image to: {FIGURE_PATH}",
        f"Saved text report to: {REPORT_PATH}",
    ]

    print_and_store(report_lines)
    build_ieee_report(cm, bert_metrics, baseline_rows, training_time)

    model.save_pretrained(BASE_DIR / "my_trained_model")
    tokenizer.save_pretrained(BASE_DIR / "my_trained_model")
