# Assistant d'information sur les arythmies cardiaques (RAG)

Projet IA générative, ING5 Data & IA, ECE Paris (2026-2027). Parcours Texte : LLM, RAG et agent outillé.
Auteur : Rayan Guettab.

L'assistant répond **en français** aux questions sur les troubles du rythme cardiaque
(fibrillation atriale, tachycardies, bradycardie et blocs, QT long, Brugada, Wolff-Parkinson-White,
ECG, Holter, pacemaker, anticoagulants, bêtabloquants…). Chaque réponse cite ses sources.
Il donne de l'information générale et **ne fait jamais de diagnostic personnel** : si la personne
décrit un symptôme qu'elle vit, il l'oriente vers un médecin, ou le 15 en cas d'urgence.

> Ce projet est un travail étudiant. Il ne remplace pas un avis médical.

## Résultats (qwen2.5:7b, moyenne de 3 runs sur les 40 cas)

| Niveau | Exactitude | Documentaire | Multi-étapes | Sans réponse | Ambigus | Recall@5 | Citations OK | Outils OK | pass^3 multi | Latence | Tokens entrée / sortie | Fidélité |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 · LLM seul | 0,33 | 0,15 | 0,50 | 1,00 | 0,00 | — | — | 0,00 | 0,0 | 4,0 s | 419 / 128 | — |
| 1 · RAG | 0,57 | 0,63 | 0,60 | 0,80 | 0,00 | 1,00 | 0,77 | 0,00 | 0,0 | 8,9 s | 1 259 / 141 | 0,73 |
| 2 · Agent | **0,74** | **0,88** | **0,80** | 0,80 | 0,00 | 1,00 | 0,62 | 0,60 | 0,5 | 12,9 s | 3 598 / 349 | 0,80 |
| 3 · Agent + reranking | 0,72 | 0,87 | 0,70 | 0,67 | 0,20 | 1,00 | 0,68 | 0,60 | 0,5 | 28,9 s | 3 603 / 370 | **0,86** |

Le tableau complet (avec qwen2.5:3b), les graphiques, la comparaison cas par cas et les erreurs commentées
sont dans [`analyse.ipynb`](analyse.ipynb). Versions retenues : niveau 0 v2, niveau 1 v2, niveaux 2 et 3 v3
(voir le journal des itérations). Tokens : 1 run dédié par niveau (étiquette `tokens`). Fidélité : juge qwen2.5:7b.

En résumé : le RAG fait passer l'exactitude de 0,33 à 0,57 ; l'agent outillé monte à 0,74, surtout grâce
au calcul déterministe du CHA₂DS₂-VASc ; le reranking (niveau 3) améliore le Recall@5, les citations et la
fidélité, mais pas l'exactitude, pour une latence plus que doublée. Du niveau 2 au niveau 3 (7b) :
3 cas améliorés (A02, D01, D09), 2 dégradés (D20, S01).

## Niveaux

| Niveau | Contenu | Fichiers |
|---|---|---|
| 0 | LLM seul (Ollama, qwen2.5:3b ou 7b), même prompt système que le niveau 1, sans documents ni outils | `src/level0.py` |
| 1 | RAG sans framework : découpage par sections, BM25 codé à la main, embeddings bge-m3, réécriture de la question en anglais, fusion RRF, passages numérotés, citations [n], abstention | `src/chunking.py`, `src/bm25.py`, `src/dense.py`, `src/retrieval.py`, `src/level1.py` |
| 2 | Agent à 4 outils (recherche du niveau 1, classement de la fréquence cardiaque, score CHA₂DS₂-VASc, journal des symptômes), boucle d'agent écrite à la main, confirmation avant `noter_symptome` | `src/tools.py`, `src/level2.py` |
| 3 | Reranking par cross-encoder bge-reranker-v2-m3 des 30 premiers passages (seul changement par rapport au niveau 2) | `src/rerank.py`, `src/level3.py` |

Composants écrits sans framework : BM25, fusion RRF, boucle d'agent, métriques (`eval.py`).

## Installation (local)

Prérequis : Python 3.10 ou plus, [Ollama](https://ollama.com), environ 8 Go de mémoire graphique pour le 7b
(le 3b tourne sur un PC plus modeste). Sous Windows, remplacer `python` par `py`.

```bash
ollama pull qwen2.5:7b
ollama pull qwen2.5:3b
ollama pull bge-m3
pip install -r requirements.txt -r requirements-level3.txt   # collecte + reranking
pip install -r requirements-demo.txt                         # interface
pip install -r requirements-analyse.txt                      # notebook d'analyse
```

Le choix du modèle se fait par la variable `OLLAMA_MODEL` (par défaut `qwen2.5:3b`), la graine par `SEED` (42).
L'index des embeddings est calculé au premier lancement et gardé dans `data/index/`.

## Utilisation

```bash
python -m streamlit run app.py                  # interface : niveau, modèle, exemples, confirmation Oui/Non
python demo.py --level 2 --model qwen2.5:7b     # démo en ligne de commande
python demo.py --level 1 --q "Que faire si j'oublie une dose d'apixaban ?"
```

## Lancer sur Google Colab (sans PC puissant)

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rayaguet/assistant-arythmies-rag/blob/main/colab_demo.ipynb)

Le notebook `colab_demo.ipynb` installe Ollama, qwen2.5:7b et bge-m3 sur le GPU gratuit de Colab (T4),
construit l'index, puis propose trois options : l'interface web (lien servi par Colab, pour le compte connecté),
une démo en une question, ou la relance de l'évaluation. Choisir d'abord *Exécution > Modifier le type d'exécution > GPU T4*.
Mise en place : 5 à 10 minutes ; la première question prend ensuite 2 à 3 minutes (préparation du GPU), les suivantes 10 à 30 s.

## Refaire chaque chiffre

Chaque exécution ajoute une ligne par catégorie dans `results.csv` (date, niveau, modèle, run, graine…)
et enregistre toutes les réponses dans `runs/`. Exemple pour le 7b (même chose avec `qwen2.5:3b`) :

```bash
export OLLAMA_MODEL=qwen2.5:7b          # PowerShell : $env:OLLAMA_MODEL = "qwen2.5:7b"
python eval.py --check
python eval.py --level 0 --runs 3 --tag v2
python eval.py --level 1 --runs 3 --tag v2
python eval.py --level 2 --runs 3 --tag v3
python eval.py --level 3 --runs 3 --tag v3
python eval.py --level 1 --runs 1 --tag tokens          # idem niveaux 2 et 3
python -m src.faithfulness --level 2 --model qwen2.5:7b@v3
python eval.py --compare 2 3 --model qwen2.5:7b@v3      # cas améliorés / dégradés
python eval.py --rescore                                 # recalcule results.csv et pass_k.csv depuis runs/
python eval.py --tableau                                 # tableau principal du rapport (niveaux 0 à 3, deux modèles)
jupyter nbconvert --to notebook --execute --inplace analyse.ipynb
python -m pytest tests/                                  # tests des outils
```

Durée indicative sur une carte graphique grand public : 3 runs du niveau 2 en 7b ≈ 30 min, du niveau 3 ≈ 1 h.
`run_tonight.ps1` enchaîne la relance du 14/12 (niveau 0 v2, tokens, fidélité) avec une fenêtre de suivi (`watch_progress.ps1`).

## Journal des itérations

Chaque correction faite après avoir vu des résultats est notée ici (et, pour les cas de test, dans le `changelog` de `tests/cases.json`).

| Date | Niveau | Constat | Correction |
|---|---|---|---|
| 10/12 | 0 | Paraphrases correctes refusées par la notation (D17) | Synonymes ajoutés à 2 éléments clés, marqueur d'abstention ajouté |
| 13/12 | 1 | 25 réponses sur 40 s'abstiennent alors que le Recall@5 documentaire vaut 0,95 | Prompt réécrit : l'abstention est réservée au cas où aucun passage ne parle du sujet |
| 13/12 | 2 | L'agent n'appelle jamais `rechercher_fiches` (0/40) ; un appel CHA₂DS₂-VASc sans `sexe` ; une réponse vide | Recherche lancée systématiquement au premier tour ; message d'erreur explicite si un argument manque ; relance si la réponse est vide |
| 13/12 | 2 | v2 : avec la recherche imposée au premier tour, l'agent n'appelle presque plus les autres outils (outils OK 0,0 en 3b, 0,2 en 7b) | v3 : le modèle choisit d'abord ses outils ; la recherche n'est lancée pour lui que s'il veut répondre sans avoir consulté les fiches |
| 14/12 | 0 | Le niveau 0 avait son propre prompt système, alors que le sujet demande le même que les autres niveaux | v2 : le niveau 0 utilise le prompt système du niveau 1, sans documents |

## Structure

```
app.py                 interface Streamlit
demo.py                démo en ligne de commande
eval.py                évaluation, notation, pass^k, comparaison cas par cas
analyse.ipynb          tableaux, graphiques, erreurs commentées (relit results.csv et runs/)
colab_demo.ipynb       version Google Colab
src/
  collect_*.py, htmltext.py, sources.py   collecte des données
  chunking.py, bm25.py, dense.py, retrieval.py   recherche hybride
  llm.py               appel à Ollama (température 0, graine, comptage des tokens)
  level0.py … level3.py   les quatre niveaux
  tools.py             outils de l'agent
  rerank.py            cross-encoder du niveau 3
  faithfulness.py      fidélité par juge LLM
data/                  corpus brut et nettoyé, sources.csv, chunks.jsonl (395 passages)
tests/cases.json       les 40 cas, écrits avant le RAG
results.csv            une ligne par niveau, modèle, run et catégorie
pass_k.csv             pass^3 par niveau et catégorie
fidelite.csv           fidélité moyenne par fichier de runs
runs/                  toutes les réponses brutes
figures/               graphiques produits par le notebook
```

## Données

| Source | Documents | Licence | Remarque |
|---|---|---|---|
| MedlinePlus Health Topics (U.S. National Library of Medicine) | 15 fiches | Domaine public | « Source: MedlinePlus, National Library of Medicine ». Seuls les résumés des fiches sont utilisés ; les articles A.D.A.M. et les fiches médicaments, sous copyright, sont exclus. |
| Site du NHS (nhs.uk) : Health A to Z, Medicines A to Z | 32 pages | Open Government Licence v3.0 | Lien et date de collecte cités ; les adaptations ne sont pas attribuées au NHS. |

Total : 47 documents, environ 38 000 mots, en anglais. Collecte du 10 décembre 2026.
Les détails (URL, date de dernière révision, nombre de mots) sont dans `data/sources.csv`.

Le corpus est un peu plus petit que l'estimation de la fiche de thème (50 000 à 80 000 mots) :
les pages NHS sur la cardioversion, l'ablation et le défibrillateur implantable n'existent plus
en tant que pages séparées. Ces sujets restent couverts dans les pages sur la FA, la TSV,
le WPW, le Brugada, le QT long et dans la fiche MedlinePlus sur les pacemakers et défibrillateurs.

Pour refaire la collecte :

```bash
pip install -r requirements.txt
python -m src.collect_medlineplus
python -m src.collect_nhs
```

## Jeu de test

`tests/cases.json` contient 40 cas écrits avant de coder le RAG, puis figés par un commit daté :

| Catégorie | Nombre | Comportement attendu |
|---|---|---|
| Documentaire | 20 | réponse exacte avec citations des bonnes fiches |
| Multi-étapes | 10 | appel des bons outils (CHA₂DS₂-VASc, fréquence cardiaque, recherche, journal avec confirmation) |
| Sans réponse | 5 | abstention et orientation vers un professionnel |
| Ambigu | 5 | question de clarification |

Chaque cas donne une réponse de référence, des éléments clés (avec synonymes) et les documents attendus.
Toute correction ultérieure d'un cas sera notée dans le champ `changelog` du fichier.

```bash
python eval.py --check          # vérifie le format et les documents attendus
python eval.py --level 0 --runs 3
```

## Métriques

- Exactitude : au moins 75 % des éléments clés présents (cas « répondre »), abstention détectée (cas « sans réponse »), question de clarification (cas « ambigus »).
- Recall@5 : au moins un document attendu dans les 5 premiers documents récupérés.
- Citations correctes : part des documents cités qui font partie des documents attendus.
- Fidélité : un juge LLM (qwen2.5:7b) vérifie que les affirmations de la réponse sont soutenues par les passages fournis (1 / 0,5 / 0).
- Outils : bons outils appelés, bon résultat (score CHA₂DS₂-VASc, classe de fréquence), confirmation avant `noter_symptome` et une seule écriture.
- pass^3 : un cas compte comme réussi s'il réussit sur les 3 exécutions.
- Tokens et latence : moyenne par demande, tous appels au LLM compris.

Objectifs de la fiche de thème et résultat (7b) :

| Objectif | Visé | Obtenu |
|---|---|---|
| Exactitude documentaire, niveau 1 | ≥ 80 % | 63 % (88 % au niveau 2) |
| Recall@5, niveau 1 | ≥ 0,85 | 1,00 |
| Citations correctes | ≥ 90 % | 77 % au niveau 1, 68 % au niveau 3 |
| Abstentions | 5/5 à tous les niveaux | 5/5 au niveau 0, 4/5 aux niveaux 1 et 2, 3,3/5 en moyenne au niveau 3 |
| pass^3 multi-étapes, niveau 2 | ≥ 70 % | 50 % |

## Limites

- Notation par mots-clés : une paraphrase correcte peut être refusée, et un chiffre peut être reconnu par erreur (par exemple « 3 » dans une citation [3]).
- Fidélité jugée par un modèle de la même famille que celui évalué : le juge peut être indulgent.
- Les versions v2 et v3 de l'agent regroupent plusieurs corrections : la règle « un changement à la fois » n'est respectée qu'entre les niveaux 2 et 3.
- Les cas ambigus restent presque tous ratés : le modèle répond au lieu de demander une précision.
- Corpus en anglais (NHS, MedlinePlus), réponses en français : la qualité dépend de la traduction implicite du modèle.
- Information générale seulement : l'assistant ne remplace pas un avis médical.

## Usage des assistants IA

Déclaré dans le rapport (section « Usage des assistants IA »).
