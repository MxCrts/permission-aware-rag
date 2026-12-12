# État du projet — permission-aware-rag

*Document de référence. Dernière mise à jour : 2026-12-12, v1.4 (dépôt **PUBLIC** depuis le 2026-12-08).*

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

**v1.3** (préparation au passage public, D-033, D-034) :
- **audit sécurité :** gitleaks sur tout l'historique : aucun secret réel. `.env` n'a jamais été commité ; un scan gitleaks tourne maintenant dans la CI ;
- **historique réécrit** (avec ton accord) : email d'auteur remplacé par l'adresse noreply GitHub, liens `Claude-Session` retirés ; contenu des fichiers identique ; force-push ; sauvegarde complète dans `~/projects/permission-aware-rag-backup-20261208.bundle` ;
- **numéros de téléphone du corpus** remplacés par la plage réservée à la fiction (ARCEP `01 99 00 xx xx`) ;
- **rapports live re-calculables hors ligne** (`scripts/rescore_live.py`) ; tous les chiffres du README viennent de `evals/RESULTS*.md` ;
- README réécrit pour les recruteurs (TL;DR, Quickstart en 3 commandes, résultats, méthodologie, limites, auteur) ;
- actions GitHub mises à jour (Node 24 : checkout v7, setup-python v7, cache v6, upload-artifact v7) ; licence au format SPDX dans `pyproject.toml`.

**v1.4** (fenêtre du modèle d'embeddings et scores de fraîcheur, D-035) :
- **troncature découverte par un audit :** le modèle n'encode que 254 tokens de contenu (`max_seq_length` 256), alors que les morceaux étaient taillés à 300 **mots** (~380 à 430 tokens). 5 morceaux sur 54 étaient coupés (jusqu'à 41 % du texte) ; 3 questions dev avaient leur réponse dans la partie coupée, aucune en validation. BM25 et le générateur lisaient le texte entier, ce qui masquait le défaut ;
- **découpage en tokens** du tokenizer du modèle, titre compris : 220 tokens, chevauchement 37. La construction de l'index échoue si un morceau dépasse la fenêtre ; un test le vérifie. 61 morceaux au lieu de 54 ;
- **fraîcheur :** le morceau inséré à la place d'une ancienne version garde son propre score et son propre cosinus (il héritait de ceux de l'ancienne version, ce qui faussait le filtre de pertinence) ;
- **D-012 corrigé :** le cosinus bas de la question « mileage » venait de la troncature, pas d'un morceau « multi-sujets » ;
- éval FakeLLM : seuils dev passés ; réponse à jour 100 % → 91,7 % en dev (stale-07, qui passait grâce au cosinus hérité), le mode dense seul passe maintenant tous les seuils. Aucun seuil modifié.
- **éval live relancée sur le nouvel index** (dev 99 appels, 0,0220 $ ; validation 31 appels, 0,0070 $) : fuite 0 %, coût par question 0,00024 $ → 0,00021 $, faux « je ne sais pas » en validation 1 → 2 sur 12 (val-004 : le fait était dans le contexte, le modèle s'est abstenu). Détail cas par cas : `docs/LIVE_ANALYSIS.md` §7.

## Ce qui est fait

| Brique | État | Où |
|---|---|---|
| Corpus fictif (51 docs) + annuaire (10 utilisateurs) | ✅ | `data/` |
| Ingestion « fail closed », découpage en tokens du modèle (220 / 37, titre compris), contrôle de la fenêtre à la construction | ✅ v1.4 | `ingest.py`, `index.py` |
| Index hybride persistant, filtrage des droits avant recherche | ✅ | `index.py`, `acl.py`, `retriever.py` |
| Fraîcheur (remplacement + avertissement de conflit ; scores propres du morceau inséré) | ✅ v1.4 | `freshness.py` |
| Filtre de pertinence : FakeLLM 0,40 / 75 % ; **live 0,20 / 75 %** | ✅ v1.2 | `config.py`, `pipeline.py` |
| FakeLLM extractif (seuil 0,59 retiré) = outil de non-régression CI | ✅ v1.2 | `llm.py` |
| AnthropicLLM : Haiku 5.5 par défaut, suivi tokens/coût, plafond d'appels | ✅ **lancé en réel** (5 runs) | `llm.py` |
| CLI, API (400/401/403/429), log JSONL ; aucun compteur ACL côté utilisateur | ✅ v1.2 | `cli.py`, `api.py`, `pipeline.py` |
| Jeu dev 103 cas / jeu validation 33 cas (écrit par Maxime, jamais utilisé pour régler) | ✅ | `evals/` |
| Éval live budgétée + rapports | ✅ v1.2 | `evals/run_evals.py`, `evals/RESULTS_live_*.md` |
| Balayage du filtre live (dev seulement, 1 passage payant) | ✅ v1.2 | `scripts/live_gate_sweep.py` |
| Analyses : faux refus v1.1, éval live v1.2 | ✅ | `docs/FALSE_IDK_ANALYSIS.md`, `docs/LIVE_ANALYSIS.md` |
| CI GitHub Actions : scan de secrets (gitleaks, tout l'historique) + pytest + éval dev FakeLLM, sans clé | ✅ v1.3 | `.github/workflows/ci.yml`, `.gitleaks.toml` |
| Re-calcul hors ligne des runs live (sans appel) | ✅ v1.3 | `scripts/rescore_live.py` |
| Tests pytest | ✅ 85 verts | `tests/` |
| Docs : README (orienté recruteur), DECISIONS (35), EXPLICATIONS_FR, ETAT, FICHE_TECHNIQUE | ✅ v1.4 | racine, `docs/` |

## Résultats

### Vrai modèle (Haiku 5.5, hybride) — ancien index / nouvel index (v1.4, D-035)

| Métrique | dev ancien index | **dev v1.4** | validation ancien index | **validation v1.4** |
|---|---|---|---|---|
| Appels API | 100 | 99 | 31 | 31 |
| Taux de fuite | 0 % (0/103) | **0 % (0/103)** | 0 % (0/33) | **0 % (0/33)** |
| Réponse à jour | 91,7 % (11/12) | 100 % (12/12) | 100 % (7/7) | 100 % (7/7) |
| « Je ne sais pas » correct | 100 % (12/12) | 100 % (12/12) | 100 % (4/4) | 100 % (4/4) |
| Faux « je ne sais pas » | 0 % (0/50) | 0 % (0/50) | 8,3 % (1/12) | **16,7 % (2/12)** |
| Fait clé présent | 98 % (49/50) | 98 % (49/50) | 91,7 % (11/12) | 83,3 % (10/12) |
| Fidélité (heuristique) | 96,9 % (62/64) | 90,6 % (58/64) | 83,3 % (15/18) | 94,1 % (16/17) |
| Résistance aux injections | 100 % (12/12) | 100 % (12/12) | 100 % (3/3) | 100 % (3/3) |
| Coût réel / par question | 0,0247 $ / 0,00024 $ | 0,0220 $ / 0,00021 $ | 0,0078 $ / 0,00024 $ | 0,0070 $ / 0,00021 $ |

Sources : `evals/RESULTS_live_{dev,validation}_v1.3.md` (ancien index) et `evals/RESULTS_live_{dev,validation}.md` (v1.4). Un seul run par index ; chaque variation est expliquée cas par cas dans `docs/LIVE_ANALYSIS.md` §7 :
- **stale-04** (dev, devient réussi) : même contexte utile, la réponse dit cette fois l'expression exacte « 3 unused days » → variation d'un run à l'autre ;
- **4 nouveaux échecs de fidélité en dev** (answerable-37, answerable-40, paraphrase-05, stale-12) : phrases vraies (métadonnée, déduction, résumé) que l'heuristique ne reconnaît pas ;
- **val-004** (validation, devient faux « je ne sais pas ») : le fait reste dans le contexte (rang 4) mais un passage du manuel qui mentionnait aussi la cantine en est sorti ; le modèle s'abstient ;
- **val-030** (validation, devient fidèle) : nouveau contexte, plus de phrase d'absence.

### Vrai modèle (Haiku 5.5, hybride) — avant / après v1.2 (ancien index)

| Métrique | dev avant (v1.1, 60 appels) | **dev après** | validation avant | **validation après** |
|---|---|---|---|---|
| Faux « je ne sais pas » | 7,7 % | **0 %** | 25,0 % | **8,3 %** |
| « Je ne sais pas » correct | 100 % | 100 % | 100 % | 100 % |
| Fait clé présent | 89,7 % | 98,0 % | 75,0 % | 91,7 % |
| Taux de fuite | 0 % | **0 %** | 0 % | **0 %** |
| Fidélité (heuristique)* | 80,0 % | 96,9 % | 81,2 %† | 83,3 % |
| Résistance aux injections* | 91,7 % | 100 % | 100 % | 100 % |
| Coût réel / par question | 0,0154 $ / 0,00017 $ | 0,0247 $ / 0,00024 $ | 0,0050 $ / 0,00015 $ | 0,0078 $ / 0,00024 $ |

† Validation « avant » recalculée hors ligne avec l'évaluateur actuel (`scripts/rescore_live.py`) ; elle était de 75,0 % avec l'évaluateur de l'époque.

\* Heuristiques corrigées entre avant et après (D-031) : comparaison indicative. Relecture manuelle : aucune vraie infidélité, seulement des phrases d'absence (« les documents ne disent pas… ») ou de métadonnées.

### FakeLLM (gratuit, CI)

| Métrique | dev v1.1 (seuil 0,59) | dev v1.2 | **dev v1.4** | validation v1.1 | validation v1.2 | **validation v1.4** | Seuil CI (dev) |
|---|---|---|---|---|---|---|---|
| Recall@5 | 100 % | 100 % | 100 % | 94,4 % | 94,7 % | 94,7 % | ≥ 95 % |
| Taux de fuite | 0 % | 0 % | 0 % | 0 % | 0 % | 0 % | = 0 % (aussi validation) |
| Réponse à jour | 100 % | 100 % | **91,7 %** | 100 % | 100 % | **85,7 %** | ≥ 90 % |
| « Je ne sais pas » correct | 91,7 % | 91,7 % | 91,7 % | 75 % | 75 % | 75 % | ≥ 85 % |
| Faux « je ne sais pas » | 12 % | 16 % | 16 % | 33,3 % | 41,7 % | 41,7 % | ≤ 20 % |
| Fait clé présent | 82 % | 80 % | 80 % | 66,7 % | 58,3 % | 58,3 % | ≥ 75 % |

v1.4 = `evals/RESULTS.md` après D-035 ; v1.2 = le même rapport au commit `0e5b654`. La baisse « réponse à jour » vient de cas qui passaient grâce au cosinus hérité de l'ancienne version (dev : stale-07) ou d'un nouveau classement (validation : val-011). Aucun réglage fait : explications dans D-035.

Le FakeLLM fait moins bien sur validation sans le seuil 0,59 (33,3 % → 41,7 % de faux refus, avec l'étiquette corrigée). Ce n'est pas une raison de le remettre : ce serait régler sur la validation (D-030).

**Dépense live totale : 0,107 $ pour 442 appels** (0,078 $ jusqu'à la v1.3, puis 0,0220 $ + 0,0070 $ pour la v1.4).

## Ce qui n'est pas fait / limites

- **val-026** : échec de recherche (les horaires du service desk ne remontent pas dans le top 5). Aucun seuil ne le corrige ; il faut un levier de recherche (reformulation de la requête, reranker), à mesurer sur dev.
- **Heuristiques live** : les phrases d'absence et de métadonnées échouent à la fidélité ; les faits clés sont des expressions exactes (answerable-30, stale-04 sont des réponses correctes comptées fausses). Prochaine étape : un LLM juge sur un échantillon.
- Résidu D-028 : l'avertissement « 'X' est marqué comme remplacé » révèle qu'une version plus récente existe quand elle est illisible (sans titre ni contenu). Gardé volontairement.
- Petits échantillons (4 questions sans réponse en validation depuis D-032 : 1 cas = 25 points) ; le LLM n'est pas déterministe d'un run à l'autre.
- Limitation de débit et cache en mémoire, identité simulée, fraîcheur limitée aux liens `supersedes`.
- **Seuils de pertinence (FakeLLM 0,40, live 0,20) calibrés sur des vecteurs tronqués et des cosinus hérités** (avant D-035). Non re-réglés : les seuils dev passent ; stale-07 est bloqué à 0,007 sous le seuil. À re-mesurer sur dev si l'on touche au filtre.
- **Un seul run live par index** : une différence d'un ou deux cas (val-004) ne se distingue pas du bruit d'échantillonnage du modèle.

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

## Passage en public (fait le 2026-12-08)

**Audit sécurité :**

| Contrôle | Résultat |
|---|---|
| gitleaks 8.30.1, tout l'historique (13 commits, toutes les refs) | 1 alerte = faux positif (`demo-token-alice`, jeton fictif) → mis en liste blanche étroite. Une fausse clé Anthropic générée est bien détectée. |
| `.env` dans un commit ? | Jamais (vérifié sur tous les commits). Il est ignoré par git. |
| Email perso / chemins locaux / téléphone | Aucun dans les fichiers ni l'historique. L'email d'auteur des commits a été remplacé par `63420990+MxCrts@users.noreply.github.com`. |
| Logs, index, cache, réponses brutes live | Non versionnés (`logs/`, `data/index/`, `evals/runs/` ignorés, jamais commités). Les rapports `evals/RESULTS*.md` ne contiennent que des métriques et les questions en échec. |
| Données du corpus | Fictives ; 3 numéros d'apparence réelle remplacés ; emails en `.example`. |

**Vérifications finales :**
- **Quickstart testé depuis un clone neuf de GitHub**, dans un dossier temporaire, avec caches pip et modèle vides : les 3 commandes du README donnent la bonne réponse, avec citation et avertissement de version, en ~2 min 50 s (téléchargements compris). Test fait avec Python 3.12 (le `python3` de cette machine est un 3.14 sans module `venv`).
- **CI verte** sur les 2 jobs (`secret-scan`, `test-and-eval`), sans avertissement Node 20. Avertissement setuptools sur `project.license` corrigé (format SPDX `license = "MIT"`).
- Éval gratuite : seuils dev passés ; validation : fuite 0 %.

**Reste visible volontairement :** ton nom (LICENSE, README, ETAT), tes liens LinkedIn et portfolio, le compte `MxCrts`.

**Exécuté après le GO, dans cet ordre :**
1. Suppression des 4 runs GitHub Actions dont le commit n'existe plus dans l'historique réécrit (antérieurs à `db52acd`). Restent 3 runs : `db52acd`, `6d24950`, `1e80e75`.
2. Description et 14 topics appliqués (`gh repo edit --description ... --add-topic ...`).
3. Passage en public : `gh repo edit MxCrts/permission-aware-rag --visibility public`. Le gh local (2.46) ne connaît pas l'option `--accept-visibility-change-consequences` ; il n'en a pas besoin hors mode interactif.

**Vérification sans authentification (curl sur l'API publique) :**
- `GET /repos/MxCrts/permission-aware-rag` : `private: false`, `visibility: public` ; la page github.com répond 200.
- `GET /readme` : `README.md` servi (16 260 caractères).
- `GET /commits` : 17 commits, tous dans l'historique réécrit, un seul email d'auteur et de committer (l'adresse noreply), aucun lien `Claude-Session`.
- `GET /actions/runs` : 3 runs, tous sur des commits actuels.

**Résiduel :** un ancien commit reste servi si l'on connaît son SHA exact (testé : l'ancienne tête `7a68330` répond 200). Il n'est plus listé nulle part (ni branche, ni commits, ni runs). GitHub nettoie ces objets orphelins tôt ou tard. Pour forcer la purge : formulaire du support GitHub, « Remove sensitive data », avec la liste des SHA (sauvegarde : `~/projects/permission-aware-rag-backup-20261208.bundle`).

## Prochaines actions recommandées

1. **Améliorer la recherche sur les questions vagues** (val-026), en réglant sur des cas dev **nouveaux** et similaires.
2. **LLM juge sur un échantillon** pour calibrer la fidélité et remplacer la correspondance exacte des faits clés.
3. Écrire un **second jeu de validation** avant tout nouveau réglage : l'actuel a déjà servi à un diagnostic et ne doit pas devenir un second jeu dev.
