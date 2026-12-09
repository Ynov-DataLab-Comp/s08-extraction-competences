import gradio as gr
from transformers import pipeline

MODEL_ID = "datalab-comp-ynov/s08-extraction-competences-groupeA"  # à adapter
ner = pipeline("token-classification", model=MODEL_ID, aggregation_strategy="simple")

def predict(texte):
    ents = ner(texte)
    return {"text": texte, "entities": [{"entity": e["entity_group"], "start": e["start"], "end": e["end"]} for e in ents]}

gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=8, label="Offre d'emploi"),
    outputs=gr.HighlightedText(label="Entités", color_map={"OUTIL": "#4C78A8", "LANGAGE": "#F58518", "COMPETENCE": "#54A24B"}),
    title="Extraction de compétences dans les offres d'emploi data",
    description="Repérer automatiquement les outils et compétences (Spark, SQL, Python...) dans une offre d'emploi.",
    examples=[["Vous développerez des pipelines Spark et Airflow en Python et SQL sur AWS, avec une approche CI/CD."]],
).launch()
