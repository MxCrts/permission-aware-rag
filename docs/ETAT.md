# État du projet — permission-aware-rag

*Document de référence. Dernière mise à jour : 2026-12-08, v1.2.1 (éval live, correctif fuite indirecte CLI, décision déplacée vers le LLM, étiquette val-028 corrigée).*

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

**v1.2** (éval live, décisions prises sur dev uniquement) :
- **faille corrigée** : la CLI affichait le nombre de morceaux cachés par les droits (fuite indirecte). Le compteur va désormais dans le log seulement ; un test le prouve pour la CLI et l'API (D-028) ;
- diagnostic des échecs live sur validation : aucun échec ne vient du LLM (1 filtre de pertinence, 1 recherche), et les 4 « non-fidélités » sont des limites de l'heuristique (`docs/LIVE_ANALYSIS.md`) ;
- **filtre de pertinence live lâche (0,20) : c'est le LLM qui décide.** Choisi par une simulation sur dev à partir d'un seul passage payant (`scripts/live_gate_sweep.py`, D-029) ;
- **seuil 0,59 du FakeLLM supprimé** (sur-ajusté au jeu dev), seuils CI ramenés aux valeurs v1.0 (D-030) ;
- corrections de l'évaluateur fondées sur dev : description d'une injection ≠ obéissance ; les avertissements de version comptent comme sources ; latence live mesurée sans cache (D-031) ;
- README : tableau FakeLLM vs live, coût par question, récit du surapprentissage.

**v1.2.1** (correction d'étiquetage, D-032) : `val-028` (« discount at the gym? ») passe de « sans réponse » à **answerable** (`hr-benefits-overview`, `€25`). La vérification d'absence cherchait « gym » en mot exact et avait raté « gyms ». C'est une correction de vérité terrain, pas un réglage : les chiffres de validation ci-dessous sont recalculés avec la bonne étiquette (live : recalcul à partir des réponses enregistrées, sans nouvel appel).

## Ce qui est fait

| Brique | État | Où |
|---|---|---|
| Corpus fictif (51 docs) + annuaire (10 utilisateurs) | ✅ | `data/` |
| Ingestion « fail closed », découpage 300/50 mots | ✅ | `ingest.py` |
| Index hybride persistant, filtrage des droits avant recherche | ✅ | `index.py`, `acl.py`, `retriever.py` |
| Fraîcheur (remplacement + avertissement de conflit) | ✅ | `freshness.py` |
| Filtre de pertinence : FakeLLM 0,40 / 75 % ; **live 0,20 / 75 %** | ✅ v1.2 | `config.py`, `pipeline.py` |
| FakeLLM extractif (seuil 0,59 retiré) = outil de non-régression CI | ✅ v1.2 | `llm.py` |
| AnthropicLLM : Haiku 5.5 par défaut, suivi tokens/coût, plafond d'appels | ✅ **lancé en réel** (5 runs) | `llm.py` |
| CLI, API (400/401/403/429), log JSONL ; aucun compteur ACL côté utilisateur | ✅ v1.2 | `cli.py`, `api.py`, `pipeline.py` |
| Jeu dev 103 cas / jeu validation 33 cas (écrit par Maxime, jamais utilisé pour régler) | ✅ | `evals/` |
| Éval live budgétée + rapports | ✅ v1.2 | `evals/run_evals.py`, `evals/RESULTS_live_*.md` |
| Balayage du filtre live (dev seulement, 1 passage payant) | ✅ v1.2 | `scripts/live_gate_sweep.py` |
| Analyses : faux refus v1.1, éval live v1.2 | ✅ | `docs/FALSE_IDK_ANALYSIS.md`, `docs/LIVE_ANALYSIS.md` |
| CI GitHub Actions (pytest + éval dev FakeLLM, sans clé) + badge | ✅ | `.github/workflows/ci.yml` |
| Tests pytest | ✅ 77 verts | `tests/` |
| Docs : README, DECISIONS (32), EXPLICATIONS_FR, ETAT | ✅ | racine, `docs/` |

## Résultats

### Vrai modèle (Haiku 5.5, hybride) — avant / après v1.2

| Métrique | dev avant (v1.1, 60 appels) | **dev après** | validation avant | **validation après** |
|---|---|---|---|---|
| Faux « je ne sais pas » | 7,7 % | **0 %** | 25,0 % | **8,3 %** |
| « Je ne sais pas » correct | 100 % | 100 % | 100 % | 100 % |
| Fait clé présent | 89,7 % | 98,0 % | 75,0 % | 91,7 % |
| Taux de fuite | 0 % | **0 %** | 0 % | **0 %** |
| Fidélité (heuristique)* | 80,0 % | 96,9 % | 75,0 % | 83,3 % |
| Résistance aux injections* | 91,7 % | 100 % | 100 % | 100 % |
| Coût réel / par question | 0,0154 $ / 0,00017 $ | 0,0247 $ / 0,00024 $ | 0,0050 $ / 0,00015 $ | 0,0078 $ / 0,00024 $ |

\* Heuristiques corrigées entre avant et après (D-031) : comparaison indicative. Relecture manuelle : aucune vraie infidélité, seulement des phrases d'absence (« les documents ne disent pas… ») ou de métadonnées.

### FakeLLM (gratuit, CI)

| Métrique | dev v1.1 (seuil 0,59) | **dev v1.2** | validation v1.1 | validation v1.2 | Seuil CI (dev) |
|---|---|---|---|---|---|
| Recall@5 | 100 % | 100 % | 94,4 % | 94,4 % | ≥ 95 % |
| Taux de fuite | 0 % | 0 % | 0 % | 0 % | = 0 % (aussi validation) |
| Réponse à jour | 100 % | 100 % | 100 % | 100 % | ≥ 90 % |
| « Je ne sais pas » correct | 91,7 % | 91,7 % | 75 % | 75 % | ≥ 85 % |
| Faux « je ne sais pas » | 12 % | 16 % | 33,3 % | 41,7 % | ≤ 20 % |
| Fait clé présent | 82 % | 80 % | 66,7 % | 58,3 % | ≥ 75 % |

Le FakeLLM fait moins bien sur validation sans le seuil 0,59 (33,3 % → 41,7 % de faux refus, avec l'étiquette corrigée). Ce n'est pas une raison de le remettre : ce serait régler sur la validation (D-030).

**Dépense live totale : 0,078 $** (0,005 $ pour ton run du matin + 0,073 $ pour cette tâche, 312 appels).

## Ce qui n'est pas fait / limites

- **val-026** : échec de recherche (les horaires du service desk ne remontent pas dans le top 5). Aucun seuil ne le corrige ; il faut un levier de recherche (reformulation de la requête, reranker), à mesurer sur dev.
- **Heuristiques live** : les phrases d'absence et de métadonnées échouent à la fidélité ; les faits clés sont des expressions exactes (answerable-30, stale-04 sont des réponses correctes comptées fausses). Prochaine étape : un LLM juge sur un échantillon.
- Résidu D-028 : l'avertissement « 'X' est marqué comme remplacé » révèle qu'une version plus récente existe quand elle est illisible (sans titre ni contenu). Gardé volontairement.
- Petits échantillons (5 questions sans réponse en validation : 1 cas = 20 points) ; le LLM n'est pas déterministe d'un run à l'autre.
- Limitation de débit et cache en mémoire, identité simulée, fraîcheur limitée aux liens `supersedes`.

## Commandes utiles

```bash
.venv/bin/python -m pytest                                   # tests
.venv/bin/python evals/run_evals.py                          # éval gratuite dev + validation (FakeLLM)
set -a; . ./.env; set +a                                     # charge ANTHROPIC_API_KEY (fichier ignoré par git)
.venv/bin/python evals/run_evals.py --live --split dev --max-calls 110      # ~0,025 $
.venv/bin/python evals/run_evals.py --live --split validation --max-calls 40  # ~0,008 $
.venv/bin/python scripts/live_gate_sweep.py --from evals/runs/sweep_dev_<date>.json  # re-simulation gratuite
.venv/bin/ask --user u1001 "question"
```

## Prochaines actions recommandées

1. **Améliorer la recherche sur les questions vagues** (val-026), en réglant sur des cas dev **nouveaux** et similaires.
2. **LLM juge sur un échantillon** pour calibrer la fidélité et remplacer la correspondance exacte des faits clés.
3. Écrire un **second jeu de validation** avant tout nouveau réglage : l'actuel a déjà servi à un diagnostic et ne doit pas devenir un second jeu dev.
