"""Загружает сохранённую модель и определяет тональность английских фраз.

Примеры запуска из корня проекта:
    python src/predict.py "The food was cold." "I love this phone."
    python src/predict.py --file phrases.txt --json
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import BertForSequenceClassification, BertTokenizer
from transformers import logging as hf_logging

MODEL_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "bert_full"
MAX_LENGTH = 96


def load(folder=MODEL_DIR):
    hf_logging.disable_progress_bar()
    tokenizer = BertTokenizer.from_pretrained(folder, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(folder, local_files_only=True)
    return model.eval(), tokenizer                  # eval() выключает dropout


def predict(model, tokenizer, texts):
    batch = tokenizer(list(texts), padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.inference_mode():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    return logits.softmax(dim=-1)[:, 1].tolist()    # второй столбец: вероятность положительной метки


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Тональность английского отзыва")
    parser.add_argument("texts", nargs="*", help="фразы в кавычках")
    parser.add_argument("--file", help="файл, одна фраза на строку")
    parser.add_argument("--json", action="store_true", help="вывести только JSON со списком вероятностей")
    args = parser.parse_args()
    texts = args.texts or Path(args.file or "").read_text(encoding="utf-8").splitlines()
    p = predict(*load(), texts)
    if args.json:
        print(json.dumps(p))
    else:
        for text, value in zip(texts, p):
            print(f"{'положительный' if value >= 0.5 else 'отрицательный'}  p1 = {value:.4f}  {text}")
