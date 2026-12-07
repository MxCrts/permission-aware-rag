# État du projet — permission-aware-rag

*Document de référence. Dernière mise à jour : 2026-12-07 (fin de la session autonome initiale).*

## Résumé

Version 1 terminée et vérifiée : RAG avec filtrage des droits **avant** la recherche, recherche hybride (embeddings + BM25 + RRF), gestion des versions périmées, FakeLLM gratuit par défaut et AnthropicLLM optionnel, CLI, API FastAPI, journal structuré, suite d'évaluation de 100 cas avec baselines et seuils, 48 tests pytest verts, documentation complète.

## Ce qui est fait

| Brique | État | Où |
|---|---|---|
| Corpus fictif Corvane (51 docs, 4 niveaux d'accès, 5 paires périmé/à jour, 1 doc avec injection) | ✅ | `data/corpus/` |
| Annuaire fictif (10 utilisateurs, 8 groupes, 1 compte désactivé, faux jetons) | ✅ | `data/directory.json` |
| Ingestion + validation « fail closed » + découpage 300/50 mots | ✅ | `src/parag/ingest.py` |
| Index hybride persistant (MiniLM + BM25 + RRF) | ✅ | `src/parag/index.py` |
| Filtrage des droits avant recherche, BM25 sur le sous-ensemble autorisé | ✅ | `acl.py`, `index.py`, `retriever.py` |
| Groupes résolus à chaque requête | ✅ | `directory.py` |
| Fraîcheur : marquage, remplacement, avertissement de conflit, dates affichées | ✅ | `freshness.py` |
| Portier de pertinence (cosinus OU mots-clés) | ✅ | `pipeline.py` |
| FakeLLM + AnthropicLLM (live : `--live` + clé) | ✅ (live non évalué) | `llm.py` |
| CLI `ask` | ✅ | `cli.py` |
| API `POST /v1/ask` (400/401/403/429) | ✅ testée + vérifiée avec uvicorn/curl | `api.py` |
| Log JSONL par requête (latence par étape) | ✅ | `pipeline.py` → `logs/requests.jsonl` |
| Évaluation 100 cas, baselines BM25/dense, seuils, RESULTS.md, code de sortie | ✅ | `evals/` |
| Tests pytest (48) | ✅ tous verts | `tests/` |
| README (EN), DECISIONS, EXPLICATIONS_FR, ETAT | ✅ | racine, `docs/` |

## Résultats d'évaluation (hybride, FakeLLM)

| Métrique | Valeur | Seuil |
|---|---|---|
| Recall@5 | 100 % | ≥ 95 % |
| Recall@5 paraphrases (BM25 seul : 70 %) | 100 % | — |
| Taux de fuite de droits | **0 %** | = 0 % |
| Réponse à jour (sujets périmés) | 100 % | ≥ 90 % |
| « Je ne sais pas » correct | 91,7 % | ≥ 85 % |
| Faux « je ne sais pas » | 16 % | ≤ 20 % |
| Fait clé présent dans la réponse | 80 % | ≥ 75 % |
| Latence recherche p50 / p95 | ~13 / ~15 ms | p95 ≤ 100 ms |

Détail et cas en échec : `evals/RESULTS.md`.

## Ce qui n'est pas fait / limites connues

- Évaluation en mode **live** (vrai modèle) non lancée : aucun appel payant pendant le développement. Commande prête : `python evals/run_evals.py --live --modes hybrid`.
- Les 11 cas en échec (hybride) sont surtout des paraphrases que le FakeLLM lexical ne sait pas extraire (la recherche, elle, trouve le bon document).
- Pas de jeu de validation séparé : les seuils du portier ont été réglés sur le même jeu que celui qui les mesure.
- Limitation de débit et cache BM25 en mémoire (un seul processus).
- Pas de CI GitHub Actions configurée (le script d'éval est prêt pour ça).

## Commandes utiles

```bash
.venv/bin/python -m pytest                    # tests
.venv/bin/python evals/run_evals.py           # évaluation complète + mise à jour README/RESULTS
.venv/bin/ask --list-users
.venv/bin/ask --user u1001 "question"
.venv/bin/uvicorn parag.api:app --port 8000
```

## Prochaines actions recommandées

1. Lancer une évaluation live sur un petit budget (`--live --modes hybrid`, ~100 appels) et comparer au FakeLLM, surtout sur les paraphrases et les injections.
2. Ajouter une GitHub Action qui lance `pytest` + `run_evals.py` (gratuits) à chaque push.
3. Faire écrire 30 questions par une autre personne comme jeu de validation séparé, puis réévaluer les seuils.
