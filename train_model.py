import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from datasets import Dataset
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------------------------
# LOAD DATA
# -------------------------
custom_df = pd.read_csv("data/custom_data.csv")

df_911 = pd.read_csv("data/911.csv")
df_911 = df_911[['title']].dropna()
df_911.rename(columns={'title': 'text'}, inplace=True)
df_911 = df_911.sample(3000, random_state=42)

# -------------------------
# AUTO LABEL
# -------------------------
def map_label(text):
    text = text.lower()
    if text.startswith("ems"):
        return "Medical Emergency"
    elif text.startswith("fire"):
        return "Fire Emergency"
    elif text.startswith("traffic"):
        return "Traffic Accident"
    else:
        return "Non-Emergency"

df_911["label"] = df_911["text"].apply(map_label)

# -------------------------
# COMBINE
# -------------------------
df = pd.concat([custom_df, df_911], ignore_index=True)

label_map = {
    "Fire Emergency": 0,
    "Traffic Accident": 1,
    "Medical Emergency": 2,
    "Crime": 3,
    "Non-Emergency": 4
}

df["label_id"] = df["label"].map(label_map)

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(example):
    return tokenizer(example["text"], truncation=True, padding="max_length")

train_dataset = train_dataset.map(tokenize)
test_dataset = test_dataset.map(tokenize)

train_dataset = train_dataset.rename_column("label_id", "labels")
test_dataset = test_dataset.rename_column("label_id", "labels")

train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=5
)

model.to(device)

# Label config (important)
model.config.id2label = {v: k for k, v in label_map.items()}
model.config.label2id = label_map

# -------------------------
# METRICS
# -------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}

# -------------------------
# TRAINING
# -------------------------
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    num_train_epochs=3,
    logging_dir="./logs",
    save_strategy="no"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

trainer.train()

model.save_pretrained("saved_model")
tokenizer.save_pretrained("saved_model")

print("Model trained and saved")