# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "evaluate",
#     "huggingface_hub",
#     "numpy",
#     "protobuf",
#     "sentencepiece",
#     "seqeval",
#     "torch",
#     "transformers",
# ]
# ///

# S08 · Extraction de compétences dans les offres d'emploi data · Fine-tuning + publication du modèle
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\02_training.py -Flavor t4-small

import os

# 02 · Fine-tuning NER
# Token classification avec `almanach/camembert-base`. Seul le 1er sous-token de chaque mot porte l'étiquette.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/datalab-s08-extraction-competences-{GROUPE}"
DATASET_ID = f"{HF_ORG}/datalab-s08-extraction-competences-dataset-{GROUPE}"
CHECKPOINT = "almanach/camembert-base"
ENTITES = ["OUTIL", "LANGAGE", "COMPETENCE"]

# Création des repos dans le resource group Ynov du labo (sinon le Hub refuse l'écriture)
from huggingface_hub import create_repo
RESOURCE_GROUP_ID = os.environ.get("RESOURCE_GROUP_ID") or None
def creer_repo(repo_id, repo_type="model"):
    create_repo(repo_id, repo_type=repo_type, exist_ok=True, resource_group_id=RESOURCE_GROUP_ID)
creer_repo(MODEL_ID)

from datasets import load_dataset
ds = load_dataset(DATASET_ID)
BIO = ds["train"].features["ner_tags"].feature.names
print(ds); print(BIO)

from transformers import AutoTokenizer, DataCollatorForTokenClassification
tok = AutoTokenizer.from_pretrained(CHECKPOINT)

def aligner(batch):
    enc = tok(batch["tokens"], is_split_into_words=True, truncation=True, max_length=512)
    labels = []
    for i, tags in enumerate(batch["ner_tags"]):
        prev, lab = None, []
        for w in enc.word_ids(batch_index=i):
            lab.append(-100 if w is None or w == prev else tags[w])   # 1er sous-token seulement
            prev = w
        labels.append(lab)
    enc["labels"] = labels
    return enc

ds_tok = ds.map(aligner, batched=True, remove_columns=ds["train"].column_names)

import numpy as np, torch, evaluate
from transformers import AutoModelForTokenClassification, TrainingArguments, Trainer
seqeval = evaluate.load("seqeval")

def metrics(p):
    preds = np.argmax(p.predictions, -1)
    vrai = [[BIO[l] for l in lab if l != -100] for lab in p.label_ids]
    pred = [[BIO[pp] for pp, l in zip(pr, lab) if l != -100] for pr, lab in zip(preds, p.label_ids)]
    r = seqeval.compute(predictions=pred, references=vrai)
    return {"precision": r["overall_precision"], "recall": r["overall_recall"], "f1": r["overall_f1"]}

model = AutoModelForTokenClassification.from_pretrained(
    CHECKPOINT, num_labels=len(BIO), id2label=dict(enumerate(BIO)), label2id={l: i for i, l in enumerate(BIO)})
args = TrainingArguments(
    output_dir="outputs", per_device_train_batch_size=8, per_device_eval_batch_size=16,
    num_train_epochs=10, learning_rate=5e-5, weight_decay=0.01, warmup_ratio=0.1,
    fp16=torch.cuda.is_available(), eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="f1", logging_steps=10,
    push_to_hub=True, hub_model_id=MODEL_ID, report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=ds_tok["train"], eval_dataset=ds_tok["validation"],
                  processing_class=tok, data_collator=DataCollatorForTokenClassification(tok), compute_metrics=metrics)

trainer.train()

print(trainer.evaluate(ds_tok["test"], metric_key_prefix="test"))

trainer.push_to_hub(finetuned_from=CHECKPOINT, dataset=DATASET_ID, tasks="token-classification", language="fr")
print("https://huggingface.co/" + MODEL_ID)

# Journal des essais
# | Essai | epochs | lr | batch | f1 val | f1 test | remarque |
# |---|---|---|---|---|---|---|
# | 1 | 10 | 5e-5 | 8 | | | |
