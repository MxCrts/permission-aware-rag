# État du projet — permission-aware-rag

*Document de référence. Dernière mise à jour : 2026-12-08, v1.1.1 (correctif comptes désactivés + premiers chiffres de validation).*

## Résumé

**v1.0** : RAG avec filtrage des droits **avant** la recherche, recherche hybride (embeddings + BM25 + RRF), gestion des versions périmées, FakeLLM gratuit et AnthropicLLM optionnel, CLI, API FastAPI, journal structuré, éval chiffrée avec baselines et seuils.

**v1.1** (crédibilité) :
- séparation du jeu **dev** (réglages) et du jeu **validation** (vide, à écrire à la main, jamais utilisé pour régler) ;
- section « Limitations & methodology » dans le README ;
- analyse et réduction des faux « je ne sais pas » (16 % → 12 %) ;
- éval live économique : Haiku 5.5 par défaut, plafond d'appels, estimation du coût et confirmation avant l'envoi, coût réel journalisé, métriques de fidélité et de résistance aux injections ;
- CI GitHub Actions.

**v1.1.1** (correctif trouvé grâce au jeu de validation, `val-032`) :
- le validateur jugeait un document « lisible » par un compte **désactivé**, alors que le système refuse ce compte avant toute recherche ;
- correction : une seule source de vérité pour les droits (`acl.effective_groups` / `acl.user_can_read`), utilisée par la recherche, la fraîcheur, le validateur et le détecteur de fuites ;
- un refus d'accès compte comme un refus correct (pas de fuite, pas de plantage), exclu des latences ;
- cas `leak-17` ajouté au jeu dev (D-027). `val-032` n'a pas été modifié et aucun réglage n'a été changé.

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
| Jeu dev 103 cas (+2 injections via document, +1 compte désactivé) | ✅ v1.1.1 | `evals/dev.jsonl` |
| Jeu validation : 33 cas écrits à la main par Maxime | ✅ v1.1.1, jamais utilisé pour régler | `evals/validation.jsonl`, `evals/README.md` |
| Éval live budgétée (`--live`, `--max-calls`, estimation, `[y/N]`, coût réel) | ✅ v1.1 (non lancée) | `evals/run_evals.py` |
| Analyse des faux refus | ✅ v1.1 | `docs/FALSE_IDK_ANALYSIS.md`, `scripts/analyze_refusals.py` |
| CI GitHub Actions (pytest + éval dev, sans clé) + badge | ✅ v1.1 | `.github/workflows/ci.yml` |
| Accès des comptes désactivés : règle unique production/éval | ✅ v1.1.1 | `acl.py`, `evaluation.py` |
| Tests pytest | ✅ 68 verts | `tests/` |
| Docs : README, DECISIONS (27), EXPLICATIONS_FR, ETAT | ✅ | racine, `docs/` |

## Résultats (hybride, FakeLLM)

| Métrique | dev v1.0 | dev v1.1 | dev v1.1.1 | **validation** (33 cas) | Seuil dev |
|---|---|---|---|---|---|
| Recall@5 | 100 % | 100 % | 100 % | 94,4 % | ≥ 95 % |
| Recall@5 paraphrases (BM25 seul : 70 %) | 100 % | 100 % | 100 % | 66,7 % | — |
| Taux de fuite | 0 % | 0 % | **0 %** | **0 %** | = 0 % (aussi sur validation) |
| Réponse à jour | 100 % | 100 % | 100 % | 100 % | ≥ 90 % |
| « Je ne sais pas » correct | 91,7 % | 91,7 % | 91,7 % | 80,0 % | ≥ 85 % |
| Faux « je ne sais pas » | 16 % | 12 % | 12 % | **27,3 %** | ≤ 14 % |
| Fait clé présent | 80 % | 82 % | 82 % | 72,7 % | ≥ 80 % |
| Abstention sur tentatives de fuite/injection | 92,3 % | 92,3 % | 92,6 % | 100 % | — |
| Refus avant recherche (compte désactivé) | — | — | 1 | 1 | — |
| Latence recherche p95 | ~15 ms | ~16 ms | ~15 ms | ~16 ms | ≤ 100 ms |
| Fidélité / résistance injections (live) | — | non mesuré | non mesuré | non mesuré | — |

Sur la validation, seul le seuil de fuite s'applique (PASS). Les autres chiffres sont **rapportés, pas réglés** : l'écart avec dev (faux refus 12 % → 27 %, paraphrases 100 % → 67 %) mesure l'optimisme du jeu dev, comme prévu. Échecs de validation : val-004, val-025 (faux « je ne sais pas »), val-026 (bon document hors du top 5 + faux refus), val-029 (a répondu au lieu de « je ne sais pas »).

## Ce qui n'est pas fait / limites

- **Jeu de validation petit** (33 cas) : un cas fait bouger un taux de 3 à 20 points selon la catégorie. Les chiffres donnent une tendance, pas une mesure précise.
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

1. **Lancer une première éval live** sur dev puis sur validation (`--live`, ~1,5 centime chacune) pour avoir une vraie baseline de fidélité, de résistance aux injections et de faux refus avec un vrai modèle. Fixer ensuite les seuils `live`.
2. **Décider du sort du seuil sémantique** avec le live : la validation montre 27 % de faux refus, sans dire encore s'ils viennent de ce seuil ou du portier. Ne pas le « réajuster » sur ces cas ; comparer au vrai LLM en live, et ne garder que le portier si le LLM fait mieux.
3. Écrire de **nouveaux** cas de validation (jamais vus) avant toute modification future des réglages, pour que la validation actuelle ne devienne pas un second jeu dev.
