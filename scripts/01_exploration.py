# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets",
#     "pandas",
#     "protobuf",
#     "sentencepiece",
#     "transformers",
# ]
# ///

# S08 · Extraction de compétences dans les offres d'emploi data · Exploration des données
# Lancer en LOCAL (lit les fichiers du repo) : tâche VS Code "Local : lancer un script"
#   ou  .\local.ps1 -Script scripts\01_exploration.py

import os
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 01 · Exploration du dataset annoté
# Nombre d'entités par type, entités les plus fréquentes, longueur des offres.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/datalab-s08-extraction-competences-{GROUPE}"
DATASET_ID = f"{HF_ORG}/datalab-s08-extraction-competences-dataset-{GROUPE}"
CHECKPOINT = "almanach/camembert-base"
ENTITES = ["OUTIL", "LANGAGE", "COMPETENCE"]

from datasets import load_dataset
ds = load_dataset(DATASET_ID)
BIO = ds["train"].features["ner_tags"].feature.names
print(ds); print(BIO)

from collections import Counter
import pandas as pd
def entites(ex):
    out, cur = [], None
    for tok, t in zip(ex["tokens"], [BIO[i] for i in ex["ner_tags"]]):
        if t.startswith("B-"):
            cur = [t[2:], tok]; out.append(cur)
        elif t.startswith("I-") and cur:
            cur[1] += " " + tok
        else:
            cur = None
    return [tuple(e) for e in out]
tout = [e for ex in ds["train"] for e in entites(ex)]
print(Counter(t for t, _ in tout))
pd.DataFrame(Counter(tout).most_common(25), columns=["entité", "nb"])

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(CHECKPOINT)
n = pd.Series([len(tok(ex["tokens"], is_split_into_words=True)["input_ids"]) for ex in ds["train"]])
print(n.describe()); print(f"{(n > 512).mean():.0%} des offres dépassent 512 sous-tokens (tronquées)")
