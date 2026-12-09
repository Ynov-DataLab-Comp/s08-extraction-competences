# Guide d'annotation

## Entités
| Étiquette | Définition | Exemples | Contre-exemples |
|---|---|---|---|
| OUTIL | Logiciel, plateforme, framework, service cloud | Spark, Airflow, Power BI, AWS, dbt, Docker | "base de données" (trop générique) |
| LANGAGE | Langage de programmation ou de requête | Python, SQL, Scala, R, Java | "anglais" (langue, pas langage) |
| COMPETENCE | Savoir-faire ou méthode | modélisation de données, data visualisation, CI/CD, machine learning | "autonome", "rigoureux" (soft skills : non annotés) |

## Règles
- Annoter le mot ou groupe de mots minimal (`Apache Spark` en entier, sans la ponctuation autour)
- Ne pas annoter les soft skills, diplômes, années d'expérience
- Doute entre OUTIL et LANGAGE : SQL = LANGAGE, PostgreSQL = OUTIL
- En cas de doute, noter le cas ci-dessous et trancher en groupe

## Cas tranchés en groupe
| Cas | Décision |
|---|---|
| | |

## Contrôle de cohérence
10 offres annotées par 2 personnes, comparaison dans `03_evaluation` (section accord inter-annotateurs).
