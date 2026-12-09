# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "numpy",
#     "pandas",
#     "protobuf",
#     "sentencepiece",
#     "seqeval",
#     "torch",
#     "transformers",
# ]
# ///

# S08 · Extraction de compétences dans les offres d'emploi data · Évaluation, figures, analyse d'erreurs
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\03_evaluation.py -Flavor t4-small

import os
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 03 · Évaluation par entité
# F1 par type d'entité (seqeval), erreurs, et test sur de nouvelles offres.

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

from huggingface_hub import upload_file
def publier_figure(path):
    """Envoie une figure / un CSV dans le repo du modèle (dossier eval/) pour la récupérer et la mettre dans docs/figures/."""
    upload_file(path_or_fileobj=path, path_in_repo=f"eval/{path}", repo_id=MODEL_ID)
    print("→", f"https://huggingface.co/{MODEL_ID}/blob/main/eval/{path}")

import torch, numpy as np, pandas as pd
from transformers import AutoTokenizer, AutoModelForTokenClassification
from seqeval.metrics import classification_report
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForTokenClassification.from_pretrained(MODEL_ID).eval()
dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev)

def predire(tokens):
    enc = tok(tokens, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
    with torch.no_grad():
        ids = model(**enc).logits.argmax(-1)[0].tolist()
    out, prev = ["O"] * len(tokens), None
    for k, w in enumerate(enc.word_ids()):
        if w is not None and w != prev:
            out[w] = model.config.id2label[ids[k]]
        prev = w
    return out

vrai = [[BIO[t] for t in ex["ner_tags"]] for ex in ds["test"]]
pred = [predire(ex["tokens"]) for ex in ds["test"]]
rapport = classification_report(vrai, pred, digits=3)
print(rapport)
open("rapport_entites.txt", "w").write(rapport); publier_figure("rapport_entites.txt")

# Erreurs (mot par mot)

err = [(ex["tokens"][k], v[k], p[k]) for ex, v, p in zip(ds["test"], vrai, pred) for k in range(len(v)) if v[k] != p[k]]
print(pd.DataFrame(err, columns=["mot", "vrai", "prédit"]).value_counts().head(30))

# Nouvelles offres
# Coller 2 ou 3 offres récentes non vues à l'entraînement.

from transformers import pipeline
ner = pipeline("token-classification", model=MODEL_ID, aggregation_strategy="simple", device=0 if torch.cuda.is_available() else -1)
OFFRE = "Nous recherchons un Data Engineer maîtrisant Python, dbt et Snowflake, à l'aise avec la modélisation dimensionnelle et Git."
print([(e["entity_group"], e["word"], round(float(e["score"]), 2)) for e in ner(OFFRE)])
