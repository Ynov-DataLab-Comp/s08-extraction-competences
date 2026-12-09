# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets",
#     "huggingface_hub",
#     "seqeval",
# ]
# ///

# S08 · Extraction de compétences dans les offres d'emploi data · Contrôle et publication du dataset sur le Hub
# Lancer en LOCAL (lit les fichiers du repo) : tâche VS Code "Local : lancer un script"
#   ou  .\local.ps1 -Script scripts\00_dataset.py

import os

# 00 · Conversion de l'export Label Studio en dataset BIO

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
creer_repo(DATASET_ID, "dataset")
creer_repo(MODEL_ID)

import json, re
export = json.load(open("data/export_labelstudio.json", encoding="utf-8"))
print(len(export), "offres dans l'export")

# Tokenisation + étiquettes BIO
# Le découpage garde ensemble `C++`, `C#`, `Node.js`, `scikit-learn`, `CI/CD`...

TOKEN_RE = re.compile(r"\w+(?:[./\-]\w+)*[+#]*|[^\w\s]")
BIO = ["O"] + [f"{p}-{e}" for e in ENTITES for p in ("B", "I")]

def vers_bio(texte, spans):
    tokens, tags = [], []
    for m in TOKEN_RE.finditer(texte):
        tag = "O"
        for (d, f, lab) in spans:
            if m.start() >= d and m.end() <= f:
                debut = not tokens or tags[-1] == "O" or tags[-1][2:] != lab or m.start() == d
                tag = ("B-" if debut else "I-") + lab
                break
        tokens.append(m.group()); tags.append(tag)
    return tokens, tags

def spans_de(annot):
    return [(x["value"]["start"], x["value"]["end"], x["value"]["labels"][0])
            for x in annot["result"] if x.get("type") == "labels"]

lignes = []
for tache in export:
    annots = [a for a in tache.get("annotations", []) if not a.get("was_cancelled")]
    if not annots:
        continue
    tokens, tags = vers_bio(tache["data"]["text"], spans_de(annots[0]))
    lignes.append({"id": str(tache["id"]), "tokens": tokens, "ner_tags": [BIO.index(t) for t in tags]})
print(len(lignes), "offres annotées")
print(list(zip(lignes[0]["tokens"], [BIO[t] for t in lignes[0]["ner_tags"]]))[:40])

# Cohérence entre annotateurs
# Pour les offres annotées par 2 personnes : F1 de l'annotateur B en prenant A comme référence. Viser > 0,8, sinon revoir le guide.

from seqeval.metrics import f1_score, classification_report
ref, hyp = [], []
for tache in export:
    annots = [a for a in tache.get("annotations", []) if not a.get("was_cancelled")]
    if len(annots) >= 2:
        ref.append(vers_bio(tache["data"]["text"], spans_de(annots[0]))[1])
        hyp.append(vers_bio(tache["data"]["text"], spans_de(annots[1]))[1])
if ref:
    print(len(ref), "offres en double annotation | F1 inter-annotateurs :", round(f1_score(ref, hyp), 3))
    print(classification_report(ref, hyp))
else:
    print("Aucune offre annotée par 2 personnes")

from datasets import Dataset, Features, Sequence, ClassLabel, Value, DatasetDict
feats = Features({"id": Value("string"), "tokens": Sequence(Value("string")), "ner_tags": Sequence(ClassLabel(names=BIO))})
full = Dataset.from_list(lignes, features=feats).shuffle(seed=42)
tmp = full.train_test_split(test_size=0.3, seed=42)
vt = tmp["test"].train_test_split(test_size=0.5, seed=42)
ds = DatasetDict({"train": tmp["train"], "validation": vt["train"], "test": vt["test"]})
print(ds)
ds.push_to_hub(DATASET_ID); print("https://huggingface.co/datasets/" + DATASET_ID)

from huggingface_hub import DatasetCard
card = DatasetCard(f"""---
language: [fr]
license: cc-by-4.0
task_categories: [token-classification]
---
# {DATASET_ID}

Dataset créé par le groupe {GROUPE} du Datalab Comp. (YLabs Ynov), projet S08 Extraction de compétences dans les offres d'emploi data.

## Contenu
Offres d'emploi data annotées en BIO. Entités : OUTIL, LANGAGE, COMPETENCE. Voir le guide d'annotation du projet.

## Constitution
(qui a écrit / collecté les données, comment, en combien de temps)

## Limites et biais
(style limité, nombre d'auteurs, couverture des cas, anonymisation)
""")
card.push_to_hub(DATASET_ID)
print("Dataset card publiée : https://huggingface.co/datasets/" + DATASET_ID)
