# Assistant d'information sur les arythmies cardiaques (RAG)

Projet IA générative, ING5 Data & IA, ECE Paris (2026-2027). Parcours Texte : LLM, RAG et agent outillé.
Auteur : Rayan Guettab.

L'assistant répond **en français** aux questions sur les troubles du rythme cardiaque
(fibrillation atriale, tachycardies, bradycardie et blocs, QT long, Brugada, Wolff-Parkinson-White,
ECG, Holter, pacemaker, anticoagulants, bêtabloquants…). Chaque réponse cite ses sources.
Il donne de l'information générale et **ne fait jamais de diagnostic personnel** : si la personne
décrit un symptôme qu'elle vit, il l'oriente vers un médecin, ou le 15 en cas d'urgence.

> Ce projet est un travail étudiant. Il ne remplace pas un avis médical.

## Niveaux

| Niveau | Contenu | État |
|---|---|---|
| 0 | LLM seul (Ollama, qwen2.5:3b) — `src/level0.py` | évalué |
| 1 | RAG sans framework : BM25 + embeddings bge-m3, fusion RRF, citations, abstention — `src/level1.py` | évalué |
| 2 | Agent à 4 outils, confirmation avant `noter_symptome` — `src/level2.py`, `src/tools.py` | évalué |
| 3 | Reranking par cross-encoder bge-reranker-v2-m3 (seul changement par rapport au niveau 2) — `src/level3.py` | en cours |

## Lancer sur Google Colab (sans PC puissant)

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rayaguet/assistant-arythmies-rag/blob/main/colab_demo.ipynb)

Le notebook `colab_demo.ipynb` installe Ollama, qwen2.5:7b et bge-m3 sur le GPU gratuit de Colab (T4),
construit l'index, puis propose trois options : l'interface web (lien public temporaire via cloudflared),
une démo en une question, ou la relance de l'évaluation. Choisir d'abord *Exécution > Modifier le type d'exécution > GPU T4*.
Mise en place : 5 à 10 minutes.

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
data/
  raw/medlineplus/   fiches MedlinePlus brutes (élément <health-topic> du XML officiel)
  raw/nhs/           pages nhs.uk brutes (HTML)
  corpus/            texte propre, un fichier .md par document
  sources.csv        une ligne par document : URL, date de collecte, date de la source, licence, nb de mots
src/
  collect_medlineplus.py   télécharge le XML MedlinePlus du jour et extrait les fiches retenues
  collect_nhs.py           télécharge les pages NHS retenues
  htmltext.py              conversion HTML -> Markdown simple
  sources.py               écriture de data/sources.csv
tests/cases.json     les 40 cas de test, écrits AVANT le RAG
eval.py              vérification des cas et évaluation d'un niveau
results.csv          scores de chaque exécution (une ligne par niveau, run et catégorie)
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
- Outils : bons outils appelés, bon résultat (score CHA₂DS₂-VASc, classe de fréquence), confirmation avant `noter_symptome`.
- pass^3 (niveau 2) : un cas multi-étapes compte comme réussi s'il réussit sur les 3 exécutions.

Objectifs (fiche de thème) : niveau 1 ≥ 80 % sur les cas documentaires, Recall@5 ≥ 0,85, ≥ 90 % de citations correctes,
5/5 abstentions à tous les niveaux ; niveau 2 pass^3 ≥ 70 % sur les cas multi-étapes et CHA₂DS₂-VASc juste dans 100 % des cas.
