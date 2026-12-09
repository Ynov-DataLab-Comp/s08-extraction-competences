# Annotation avec Label Studio

1. Installer et lancer (en local) : `pip install label-studio` puis `label-studio start`
2. Créer un projet > **Labeling Setup** > **Custom template** > coller `config.xml`
3. **Import** : `data/offres.csv` (une colonne `text`, une offre par ligne)
4. Se répartir les offres (filtre par ID). 10 offres annotées par 2 personnes pour mesurer la cohérence
5. **Export** > **JSON** > enregistrer dans `data/export_labelstudio.json` puis lancer `notebooks/00_dataset.ipynb`
