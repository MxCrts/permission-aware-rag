# État du projet — permission-aware-rag

*Document de référence. Dernière mise à jour : 2026-12-07, fin de la v1.1.*

## Résumé

**v1.0** : RAG avec filtrage des droits **avant** la recherche, recherche hybride (embeddings + BM25 + RRF), gestion des versions périmées, FakeLLM gratuit et AnthropicLLM optionnel, CLI, API FastAPI, journal structuré, éval chiffrée avec baselines et seuils.

**v1.1** (crédibilité) :
- séparation du jeu **dev** (réglages) et du jeu **validation** (vide, à écrire à la main, jamais utilisé pour régler) ;
- section « Limitations & methodology » dans le README ;
- analyse et réduction des faux « je ne sais pas » (16 % → 12 %) ;
- éval live économique : Haiku 5.5 par défaut, plafond d'appels, estimation du coût et confirmation avant l'envoi, coût réel journalisé, métriques de fidélité et de résistance aux injections ;
- CI GitHub Actions.

## Ce qui est fait

| Brique | État | Où |
|---|---|---|
| Corpus fictif (51 docs) + annuaire (10 utilisateurs) | ✅ | `data/` |
| Ingestion « fail closed », découpage 300/50 mots | ✅ | `ingest.py` |
| Index hybride persistant, filtrage des droits avant recherche | ✅ | `index.py`, `acl.py`, `retriever.py` |
| Fraîcheur (remplacement + avertissement de conflit) | ✅ | `freshness.py` |
| Portier de pertinence (cosinus 0,40 OU mots-clés 75 %) | ✅ inchangé en v1.1 | `pipeline.py` |
| FakeLLM avec critère sémantique par phrase (≥ 0,59) | ✅ v1.1 | `llm.py` |
| AnthropicLLM : Haiku 5.5 par défaut, suivi tokens/coût, plafond d'appels | ✅ v1.1 (non lancé en réel) | `llm.py` |
| CLI, API (400/401/403/429), log JSONL | ✅ | `cli.py`, `api.py`, `pipeline.py` |
| Jeu dev 102 cas (+2 injections via document) | ✅ v1.1 | `evals/dev.jsonl` |
| Jeu validation : fichier vide + format documenté | ✅ v1.1, **à remplir par Maxime** | `evals/validation.jsonl`, `evals/README.md` |
| Éval live budgétée (`--live`, `--max-calls`, estimation, `[y/N]`, coût réel) | ✅ v1.1 (non lancée) | `evals/run_evals.py` |
| Analyse des faux refus | ✅ v1.1 | `docs/FALSE_IDK_ANALYSIS.md`, `scripts/analyze_refusals.py` |
| CI GitHub Actions (pytest + éval dev, sans clé) + badge | ✅ v1.1 | `.github/workflows/ci.yml` |
| Tests pytest | ✅ 59 verts | `tests/` |
| Docs : README, DECISIONS (26), EXPLICATIONS_FR, ETAT | ✅ | racine, `docs/` |

## Résultats (jeu dev, hybride, FakeLLM)

| Métrique | v1.0 | v1.1 | Seuil v1.1 |
|---|---|---|---|
| Recall@5 | 100 % | 100 % | ≥ 95 % |
| Recall@5 paraphrases (BM25 seul : 70 %) | 100 % | 100 % | — |
| Taux de fuite | 0 % | **0 %** | = 0 % |
| Réponse à jour | 100 % | 100 % | ≥ 90 % |
| « Je ne sais pas » correct | 91,7 % | 91,7 % | ≥ 85 % |
| Faux « je ne sais pas » | 16 % | **12 %** | ≤ 14 % (était 20 %) |
| Fait clé présent | 80 % | **82 %** | ≥ 80 % (était 75 %) |
| Abstention sur tentatives de fuite/injection | 92,3 % | 92,3 % | — |
| Latence recherche p95 | ~15 ms | ~16 ms | ≤ 100 ms |
| Jeu validation | — | vide | fuite = 0 % seulement |
| Fidélité / résistance injections (live) | — | non mesuré | — |

## Ce qui n'est pas fait / limites

- **Jeu de validation vide** : aucun chiffre de généralisation n'existe encore.
- **Éval live jamais lancée** (demande explicite). Commande : `python evals/run_evals.py --live`, coût estimé ~0,015 $.
- Faux refus à 12 % au lieu de 8 % visés : impossible sans faire chuter le « je ne sais pas » correct. Explication dans `docs/FALSE_IDK_ANALYSIS.md`.
- Le seuil sémantique (0,59) est fragile : il tient dans une fenêtre de 0,015.
- Fidélité et résistance aux injections sont des heuristiques, pas un « LLM juge ».
- Limitation de débit et cache en mémoire, identité simulée, fraîcheur limitée aux liens `supersedes`.

## Commandes utiles

```bash
.venv/bin/python -m pytest                          # tests
.venv/bin/python evals/run_evals.py                 # éval gratuite dev (+ validation si remplie)
.venv/bin/python evals/run_evals.py --live          # éval payante, demande confirmation
.venv/bin/python scripts/analyze_refusals.py        # diagnostic des faux refus (dev seulement)
.venv/bin/ask --user u1001 "question"
```

## Prochaines actions recommandées

1. **Écrire 30 à 40 cas dans `evals/validation.jsonl`** (format dans `evals/README.md`), surtout des paraphrases et des questions sans réponse, sans regarder les réponses du système. Lancer ensuite `python evals/run_evals.py`.
2. **Lancer une première éval live** sur dev puis sur validation (`--live`, ~1,5 centime chacune) pour avoir une vraie baseline de fidélité, de résistance aux injections et de faux refus avec un vrai modèle. Fixer ensuite les seuils `live`.
3. **Décider du sort du seuil sémantique** selon le résultat de la validation. S'il ne généralise pas, le laisser au LLM réel et ne garder que le portier.
