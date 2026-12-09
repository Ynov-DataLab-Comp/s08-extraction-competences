# Cahier des charges · S08 Extraction de compétences dans les offres d'emploi data

- **Groupe** :
- **Membres** :
- **Validé par le directeur de labo le** :

## Contexte
Un étudiant en recherche d'alternance veut savoir quelles compétences reviennent le plus dans les offres data.

## Objectif
Fine-tuner un modèle qui repère les entités OUTIL, LANGAGE et COMPETENCE dans une offre d'emploi.

## Périmètre
| Dans le périmètre | Hors périmètre |
|---|---|
| 3 types d'entités, environ 150 offres annotées, publication du dataset, démo Gradio qui surligne les entités | Scraping automatisé à grande échelle, matching CV / offre |

## Données
Environ 150 offres d'emploi data collectées à la main, annotées dans Label Studio (config dans `labelstudio/config.xml`), exportées en JSON puis converties en BIO par `00_dataset`. Dataset publié sur le Hub.

## Solution technique
| | |
|---|---|
| Modèle de base | `almanach/camembert-base` |
| Techniques | Trainer |
| Métrique | F1 par entité (seqeval) |
| Démo | Space Gradio |

## Critères de réussite
- [ ] F1 global ≥ 0,75 (seqeval)
- [ ] Guide d'annotation rédigé (`docs/guide_annotation.md`)

## Découpage
| Demi-journée | Contenu |
|---|---|
| 1 | Analyse du sujet et validation du cahier des charges, guide d'annotation, collecte des offres, début d'annotation |
| 2 | Fin d'annotation, publication du dataset, fine-tuning |
| 3 | Évaluation par entité, model card, publication et Space, REX et mémoire technique |

## Points d'attention
- L'annotation prend du temps : se répartir les offres et vérifier la cohérence entre annotateurs.

## Répartition des rôles
| Membre | Rôle principal | Notebook / fichier |
|---|---|---|
| | | |
| | | |
| | | |
