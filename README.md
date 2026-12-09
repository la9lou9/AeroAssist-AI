# AeroAssist-TN

**Assistant aéroportuaire en darija tunisienne — texte et voix**

NLU multi-tâches · NER · gestion de dialogue · RAG hybride · agent LLM avec outils · STT / TTS

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2%2Bcu118-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-4.44.2-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)
![CI](https://github.com/medaminesalhi/AeroAssist-AI/actions/workflows/ci.yml/badge.svg?branch=aeroassist-tn-v2)

> **Projet académique :** les vols sont simulés. Les informations produites ne constituent pas des informations de vol en temps réel.

## Démarrage rapide

```bash
git clone --branch aeroassist-tn-v2 https://github.com/medaminesalhi/AeroAssist-AI.git
cd AeroAssist-AI
python -m venv .venv && source .venv/bin/activate

# Démo texte/vols sans GPU ni torche (léger) :
python -m pip install -r requirements-dev.txt

# Ou pile complète (entraînement + STT/TTS) :
# python -m pip install -r requirements-v2.txt

cp .env.example .env          # facultatif : clés OpenRouter / Fish Audio
python -m uvicorn src.v2.api:app --reload
# http://127.0.0.1:8000  ·  /docs

# Ou en une commande (image légère, démo texte/vols/RAG) :
# docker compose up --build
```

Sans clé `OPENROUTER_API_KEY`, `/api/chat` répond quand même : le manager de
dialogue à règles, SQLite et les templates ancrés remplacent l'agent LLM.
Sans GPU, le STT et le TTS local sont indisponibles, mais le texte, les vols et
le RAG fonctionnent.

## Sommaire

- [Démarrage rapide](#démarrage-rapide)
- [Vue d'ensemble](#1-vue-densemble)
- [Architecture](#2-architecture)
- [Structure du dépôt](#3-structure-du-dépôt)
- [Données](#4-données)
- [Modèles et composants](#5-modèles-et-composants)
- [Outils de l'agent](#6-outils-de-lagent--rag-et-sqlite)
- [API et interfaces](#7-api-et-interfaces)
- [Installation et démarrage](#8-installation-et-démarrage)
- [Entraînement et évaluation](#9-entraînement-et-évaluation)
- [Résultats](#10-résultats)
- [Limites et licences](#11-limites-et-licences)
- [Développement et qualité](#12-développement-et-qualité)

## 1. Vue d'ensemble

AeroAssist-TN répond aux questions de passagers en darija tunisienne, écrite en arabe ou en
Arabizi, avec du code-switching français/anglais. Il couvre le statut des vols, les portes, les
terminaux, les horaires, les bagages, les documents, les transports, les services de l'aéroport et
les réclamations.

Le passager peut écrire ou parler. Chaque message est d'abord compris : thème, intention,
sentiment, émotion et entités. Une décision de dialogue suit, puis l'information est
récupérée soit dans une base de vols SQLite, soit dans une base de connaissances (RAG hybride).
Une réponse en darija est enfin produite, puis lue à voix haute si l'utilisateur le demande.

Le projet compare volontairement plusieurs familles de modèles pour chaque tâche : classiques,
réseaux de neurones entraînés de zéro et Transformers pré-entraînés.

## 2. Architecture

```mermaid
flowchart TD
    U[Utilisateur : texte ou voix] --> I[Interface web / Gradio]
    I -->|Audio| STT[STT : Whisper Small tunisien]
    I -->|Texte| NLU[NLU : MARBERTv2 + CRF et regex]
    STT --> NLU
    NLU --> DM[Dialogue : règles et mémoire des slots]
    DM --> A[Agent LLM : LangChain / OpenRouter]
    I -->|Message et historique| A
    A -->|search_rag| RAG[RAG hybride : BM25 + E5 + RRF]
    A -->|query_flights| DB[SQLite : vols simulés]
    RAG -->|Passages| A
    DB -->|Résultats| A
    A --> R[Réponse textuelle en darija]
    R -->|Lecture demandée| TTS[TTS : Fish Audio]
    R --> I
    TTS --> I
```

Replis. Chaque étape a une solution de secours pour que la démo reste utilisable sans GPU,
sans clé d'API ou quand un modèle manque :

| Étape | Principal | Repli |
| --- | --- | --- |
| NLU | MARBERTv2 multi-tâches | modèles TF-IDF classiques, puis règles par mots-clés |
| NER | CRF + regex | regex seule |
| Réponse | agent LLM avec outils (OpenRouter) | manager à règles + templates ancrés |
| RAG | BM25 + E5 fusionnés | BM25 seul |
| STT | Whisper-small tunisien | Whisper-small, puis Vosk LinTO |
| TTS | Fish Audio | Edge-TTS, puis synthèse du navigateur |

## 3. Structure du dépôt

```text
AeroAssist-AI/
├── src/v2/
│   ├── api.py                # FastAPI : chat, STT, TTS, vols SQLite, RAG hybride, NLU
│   ├── static/index.html     # interface web (texte + micro + lecture vocale)
│   ├── gradio_app.py         # interface Gradio branchée sur la même API
│   ├── text.py               # normalisation arabe/Arabizi sûre pour les offsets, BIO
│   ├── data.py               # chemins, lecture JSONL/JSON, splits
│   ├── prepare.py            # audit du corpus + sous-datasets par tâche
│   ├── preprocess.py         # prétraitements raw / norm / norm_stem / norm_arabizi
│   ├── train_classical.py    # TF-IDF + LinearSVC / LogReg / ComplementNB
│   ├── train_neural.py       # BiLSTM et CNN entraînés de zéro
│   ├── train_transformer.py  # MARBERTv2 multi-tâches (4 têtes)
│   ├── train_ner.py          # NER : CRF (pycrfsuite) et classification de tokens
│   ├── dialogue.py           # manager de dialogue à règles, mémoire de slots, routage
│   ├── rag.py                # BM25, E5-small, fusion RRF, rerank cross-encoder
│   ├── nlg.py                # templates ancrés + agent LangChain (OpenRouter)
│   ├── train_nlg.py          # fine-tuning mT5-small conditionné au contexte
│   ├── train_qwen_sft.py     # SFT LoRA de Qwen pour la génération en darija
│   ├── e2e.py                # évaluation bout en bout du pipeline texte
│   ├── robustness.py         # analyse par écriture / bruit / entité / intention
│   ├── asr.py                # moteur STT : Silero VAD, fenêtres ≤ 28 s, Whisper, correction non destructive
│   ├── asr_tune.py           # sélection automatique du décodage (dev) + mesure finale (held-out)
│   ├── asr_eval.py           # évaluation STT sur SLURP-TN
│   ├── tts.py / tts_eval.py  # adaptateurs TTS (Fish, Edge, Silma, XTTS) + évaluation
│   └── report.py             # génère le rapport à partir des JSON de reports/v2
├── data/
│   ├── raw/v2/               # corpus V2 (30 000 tours) + base de connaissances (224 passages)
│   ├── raw/slurp_tn/         # SLURP-TN (audio tunisien réel, split test)
│   ├── processed/v2/         # sous-datasets par tâche + airport.sqlite3 + sorties TTS
│   ├── knowledge/            # document officiel Tunisair (raw HTML + version approuvée)
│   ├── sft_6000/             # jeu SFT de 6 000 exemples pour la génération
│   └── sft_6000_builder/     # générateur du jeu SFT
├── models/v2/                # classical · neural · transformer · ner · nlg · rag · asr
├── reports/v2/               # métriques JSON/MD, logs
├── scripts/kaggle_qwen_sft/  # entraînement Qwen sur Kaggle (GPU)
├── tests/                    # pytest : texte, dialogue, ASR, API (smoke)
├── .github/workflows/ci.yml  # CI : ruff + compileall + pytest (3.10 / 3.12)
├── pyproject.toml            # métadonnées, extras, ruff, pytest
├── Makefile                  # install · dev · test · lint · api · prepare
├── Dockerfile                # image de démo (texte/vols/RAG, sans GPU)
├── docker-compose.yml        # docker compose up --build
├── requirements-v2.txt       # pile complète
├── requirements-demo.txt     # runtime minimal de la démo
├── requirements-dev.txt      # environnement léger (tests + démo texte)
└── .env.example              # variables : OpenRouter, Fish Audio, choix du TTS
```

> `data/raw/` et `models/` ne sont pas versionnés (corpus et poids lourds). Un
> clone neuf démarre donc en **mode dégradé** : vols simulés + document Tunisair
> approuvé + NLU à règles/classique. Déposez le corpus dans `data/raw/v2/` puis
> lancez `python -m src.v2.prepare` pour activer les 224 passages de la base de
> connaissances et les sous-datasets.

## 4. Données

### 4.1 Corpus AeroAssist-TN V2

Source : AeroAssist_TN_dataset_V2_30000.zip, extrait dans data/raw/v2/.

| Propriété | Valeur |
| --- | --- |
| Tours | 30 000 : train 21 000 · validation 4 500 · test 4 500 (splits figés) |
| Dialogues | 25 151, dont 1 657 multi-tours |
| Écriture | 15 141 en arabe · 14 859 en Arabizi |
| Bruit | 42,46 % de tours bruités (fautes, Arabizi, code-switching) |
| Sources | 23 457 templates curés · 6 506 dialogues curés · 37 exemples V1 conservés |
| Contexte | 5 650 tours avec résultat d'API vol · 23 153 avec documents RAG · 513 hybrides |
| Entités | 15 types, offsets Python sur text_raw (début inclus, fin exclue) |

Étiquettes :

| Tâche | Classes |
| --- | --- |
| topic | 10 (vol, embarquement, checkin, services, reservation, documents, transport, reclamations…) |
| intent | 41 (statut_vol, heure_depart, porte_embarquement, checkin_online, taxi, wifi…) |
| sentiment | 3 (neutre, négatif, positif) |
| emotion | 8 (neutre, inquiétude, frustration, joie, satisfaction, colère, soulagement, tristesse) |
| NER | DATE, AIRPORT, AIRLINE, FLIGHT_NUMBER, DESTINATION, TIME, BOOKING_REFERENCE, PRICE, QUANTITY, TERMINAL, WEIGHT, GATE, VOLUME, BATTERY_CAPACITY, AGE |

python -m src.v2.prepare produit les sous-datasets
data/processed/v2/{train,validation,test}/{topic,intent,sentiment,emotion,ner,dialogue,nlg,retrieval}.jsonl
ainsi que l'audit reports/v2/dataset_audit.json.

### 4.2 Données réelles

| Jeu | Usage | Emplacement |
| --- | --- | --- |
| SLURP-TN (Elyadata), split test, 893 énoncés audio | évaluation STT sur parole tunisienne réelle avec code-switching | data/raw/slurp_tn/ |
| Politique bagages Tunisair (tunisair.com) | document officiel du RAG | data/knowledge/raw/ (HTML) → data/knowledge/approved/ (JSON) |

### 4.3 Jeu SFT (génération)

data/sft_6000/ contient environ 6 000 exemples de génération en darija avec la provenance de
chaque exemple. Ils servent au fine-tuning LoRA de Qwen (train_qwen_sft.py,
scripts/kaggle_qwen_sft/).

## 5. Modèles et composants

| Brique | Modèle(s) | Fichiers |
| --- | --- | --- |
| NLU classique | TF-IDF (mots, caractères, union) + LinearSVC / LogReg / ComplementNB | models/v2/classical/*.joblib |
| NLU neuronale | BiLSTM et CNN entraînés de zéro | models/v2/neural/*.pt |
| NLU Transformer | UBC-NLP/MARBERTv2, encodeur partagé + 4 têtes | models/v2/transformer/UBC-NLP__MARBERTv2_multitask.pt |
| NER | CRF (pycrfsuite) + regex pour vols et heures | models/v2/ner/crf.crfsuite |
| RAG | BM25 + intfloat/multilingual-e5-small, fusion RRF (k = 60) ; rerank cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 évalué dans rag.py | API : index Chroma dans data/processed/v2/chroma_db/ · éval : models/v2/rag/e5_documents.npz |
| Génération | agent LangChain via OpenRouter (modèle par défaut google/gemini-4-hydrogen) ; repli templates ancrés ; mT5-small ; Qwen2.5-0.5B + LoRA (essai) | models/v2/nlg/ |
| STT | TheBiggyBang/whisper-small-tunisian-derja (fp16) + Silero VAD v6 + faisceau de 5 + prompt de style ; correction non destructive ; replis openai/whisper-small et linagora/linto-asr-ar-tn-0.1 (Vosk) | cache Hugging Face, models/v2/asr/decoding.json |
| TTS | Fish Audio s3-pro-free (cloud) ; replis Edge-TTS ar-TN-ReemNeural puis synthèse du navigateur ; Ghazouaniwala/silma-tts-derja (F5-TTS, local) en option | src/v2/tts.py |

Contrainte matérielle. Tout est dimensionné pour une RTX 3050 Ti avec 4 Go de VRAM et
CUDA 11.8. Les modèles sont chargés à la demande, un seul gros modèle à la fois sur le GPU.

## 6. Outils de l'agent : RAG et SQLite

L'agent (run_darija_agent dans src/v2/nlg.py) reçoit le message, l'historique, les sorties
NLU/NER, et deux outils.

### search_rag — RAG hybride (HybridKnowledge, src/v2/api.py)

BM25 sur les textes normalisés et tokenisés (prise en charge de l'arabe et de l'Arabizi).

E5-small : embeddings denses de la question (query:) et des passages (passage:). L'API
persiste l'index dans Chroma (`data/processed/v2/chroma_db/`) ; l'évaluation hors ligne
(`rag.py`) met les vecteurs en cache dans `models/v2/rag/e5_documents.npz`.

Fusion RRF des 30 meilleurs résultats de chaque méthode, puis les top_k premiers passages
sont renvoyés. Si E5/Chroma n'est pas disponible, BM25 seul prend le relais.

Base indexée : 225 documents lorsque `data/raw/v2/knowledge_base.jsonl` est présent ;
sinon 1 document officiel (`data/knowledge/approved/`).

224 passages couvrant une trentaine de thèmes : bagages, poids en soute, suppléments, contrôle,
liquides, batteries, objets interdits, réservation, modification, annulation, remboursement,
check-in, carte d'embarquement, comptoir, correspondance, taxi, bus, parking, location, wifi,
restauration, assistance, objets perdus, passeport, visa, réclamations…

1 document officiel : la politique bagages de Tunisair, marquée official_approved.

### query_flights — base SQLite (data/processed/v2/airport.sqlite3)

La table flights contient numéro, destination, date, statut, retard, départ prévu et estimé,
arrivée estimée, porte, terminal, heure d'embarquement et source. Elle compte 3 824 vols sur
54 destinations, datés de 2027 : 2 005 retardés, 1 456 prévus, 244 annulés, 119 au statut inconnu.

| Fonction | Rôle |
| --- | --- |
| init_db() | crée la table et la remplit avec les api_result du corpus + 25 vols supplémentaires |
| get_flight(numéro, date) | un vol par numéro (et date) |
| list_flights(statut) | liste filtrée par statut |
| search_flights(numéro \| destination \| statut) | recherche combinée, utilisée par l'agent |

## 7. API et interfaces

| Méthode | Route | Rôle |
| --- | --- | --- |
| GET | / | interface web |
| GET | /health | état, nombre de vols, tâches NLU chargées, nombre de documents RAG |
| GET | /flights | liste de vols filtrée par statut |
| GET | /flights/{numero} | détail d'un vol |
| GET | /flights/{numero}/status | statut, retard, départ estimé |
| POST | /api/chat | pipeline complet : texte → réponse darija + NLU + plan + contexte |
| POST | /api/transcribe | audio (WAV, WebM, MP3…) → texte |
| POST | /api/tts | texte → audio ; l'en-tête X-TTS-Engine indique le moteur utilisé |

La documentation OpenAPI est disponible sur [`/docs`](http://127.0.0.1:8000/docs).

## 8. Installation et démarrage

Environnement testé : Python 3.10, torch 2.1.2+cu118, transformers 4.44.2.

```bash
# Pile complète (entraînement, STT/TTS) :
python -m pip install -r requirements-v2.txt

# Ou environnement léger pour la démo texte/vols et les tests :
python -m pip install -r requirements-dev.txt

# Configuration : copier puis remplir (facultatif pour la démo texte)
cp .env.example .env
```

Sous PowerShell, remplacer `cp` par `Copy-Item` et activer l'encodage UTF-8 avec
`$env:PYTHONIOENCODING = 'utf-8'`.

Variables de .env :

| Variable | Rôle |
| --- | --- |
| OPENROUTER_API_KEY, OPENROUTER_MODEL, OPENROUTER_BASE_URL | agent LLM ; sans clé, repli automatique sur le manager à règles + templates |
| TTS_PROVIDER | fish (défaut), silma ou edge |
| FISH_API_KEY, FISH_TTS_MODEL, FISH_VOICE_ID, FISH_TIMEOUT | Fish Audio ; s3-pro-free passe par une file d'attente (~60 s mesurées pour une phrase) |

.env est ignoré par git : ne jamais y committer de clé.

```bash
python -m src.v2.prepare                         # audit + sous-datasets (corpus requis)
python -m uvicorn src.v2.api:app --reload        # http://127.0.0.1:8000  ·  /docs
```

Dans un second terminal, pendant que l'API tourne :

```bash
python -m src.v2.gradio_app                      # http://127.0.0.1:7860
```

Les mêmes tâches sont disponibles via `make` : `make dev`, `make test`,
`make lint`, `make api`, `make gradio`, `make prepare`.

## 9. Entraînement et évaluation

Les commandes suivantes sont celles du projet ; les expériences sont indépendantes et ne sont pas nécessaires pour démarrer la démo si les modèles sont déjà disponibles.

```bash
python -m src.v2.train_classical                         # NLU classique (sélection sur validation)
python -m src.v2.train_neural --epochs 5                 # BiLSTM / CNN
python -m src.v2.train_transformer --epochs 1 --batch-size 16
python -m src.v2.train_ner --method crf
python -m src.v2.train_ner --method transformer --epochs 2
python -m src.v2.dialogue --split test                   # dialogue, intentions gold
python -m src.v2.dialogue --split test --intent-model models/v2/classical/intent.joblib
python -m src.v2.e2e                                     # bout en bout
python -m src.v2.rag --split test
python -m src.v2.nlg --limit 500
python -m src.v2.train_nlg --epochs 1 --limit-train 8000
python -m src.v2.asr_eval --limit 200                    # STT sur SLURP-TN
python -m src.v2.asr_tune                                # réglage du décodage STT -> models/v2/asr/decoding.json
python -m src.v2.report                                  # rapport final
```

Règle d'évaluation : les hyperparamètres sont choisis sur la validation, et le test n'est
évalué qu'une seule fois.

## 10. Résultats

Les chiffres ci-dessous sont ceux rapportés dans `reports/v2/`. Les résultats du NLU et du dialogue concernent le corpus V2, principalement synthétique ; ils ne démontrent pas à eux seuls la robustesse sur des demandes spontanées.

### NLU — macro-F1 sur le test

| Tâche | Classique (meilleur) | BiLSTM | CNN | MARBERTv2 (1 époque) |
| --- | --- | --- | --- | --- |
| topic (10) | 0,854 (ComplementNB) | 0,687 | 0,740 | 0,832 |
| intent (41) | 0,678 (ComplementNB) | 0,379 | 0,457 | 0,712 |
| sentiment (3) | 0,982 (LinearSVC) | 0,982 | 0,982 | 0,963 |
| emotion (8) | 0,976 (LinearSVC) | 0,970 | 0,979 | 0,957 |

Les prétraitements (normalisation, stemming léger, conversion Arabizi) changent peu les scores ;
voir reports/v2/nlu_classical.md.

### NER — CRF

| Split | Précision | Rappel | F1 entités |
| --- | --- | --- | --- |
| validation | 0,995 | 0,999 | 0,997 |
| test | 1,000 | 0,992 | 0,996 |

### Dialogue et bout en bout (4 500 tours, 3 753 dialogues)

| Condition | Intent acc. | Action acc. | Succès dialogue | Réponses ancrées | Latence |
| --- | --- | --- | --- | --- | --- |
| Intentions gold (borne haute) | 1,000 | 0,981 | 0,977 | 1,000 | ≈ 0 ms |
| Pipeline complet (intent + NER prédits) | 0,693 | 0,679 | 0,705 | 1,000 | 25,8 ms |

Sur les 270 tours évalués avec report de slot, 100 % des reports sont exacts.

### Génération (templates, 500 exemples)

BLEU 29,3 · chrF 47,7 · ROUGE-L 0,402 · taux ancré 1,0. BLEU et ROUGE mesurent la formulation, pas
la justesse des faits.

Essai Qwen2.5-0.5B + LoRA (nlg_qwen_lora_smoke.json) : 83 exemples d'entraînement, perplexité de
test 3,29, pic de VRAM 2,1 Go.

### STT — choix du modèle sur SLURP-TN (données réelles)

Comparaison exploratoire sur les 20 premiers énoncés du test, un modèle à la fois sur le GPU,
décodage forcé en arabe :

| Modèle | WER | CER | Latence moy. | Pic VRAM |
| --- | --- | --- | --- | --- |
| TheBiggyBang/whisper-small-tunisian-derja (fp16) — retenu | 61,2 % | 40,1 % | 1,0 s | 0,55 Go |
| TuniSpeech-AI/whisper-tunisian-dialect (large-v2, 8 bits) | 80,2 % | 48,0 % | 7,7 s | 1,8 Go |

### STT — réglage du décodage de Whisper-small tunisien

`python -m src.v2.asr_tune` mélange les 893 énoncés de SLURP-TN (graine 42) et les sépare en deux :
**dev (300)** pour choisir les réglages, **held-out (593)** mesuré une seule fois. Chaque étape ne
garde un réglage que s'il baisse le WER dev **et** reste sous 2 s par énoncé.

| Étape (dev) | Réglage gardé | WER dev |
| --- | --- | --- |
| langue / anti-répétition | langue auto, sans anti-répétition | 56,7 % |
| faisceau | 5 hypothèses | 55,6 % |
| détection de voix | Silero VAD activée | 55,5 % |
| prompt | prompt « aéroport » (le prompt « code-switching » : 54,9 % mais 7,5 s/énoncé, rejeté) | 54,1 % |

Résultat final sur les **593 énoncés held-out** (`reports/v2/asr_tuning.md`) :

| | WER | CER | WER phrases code-switchées | Mots latins retrouvés | Latence moy. | p95 | Pic VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Avant (réglages d'origine de l'API) | 53,8 % | 28,7 % | 59,6 % | 10,7 % | 0,94 s | 1,57 s | 547 Mo |
| **Après (réglages choisis)** | **52,6 %** | **26,0 %** | **58,3 %** | **18,4 %** | 1,16 s | 1,86 s | 804 Mo |

- Le prompt « aéroport » n'apporte aucun mot métier à SLURP-TN : les seuls mots partagés avec les
  références sont des mots courants de darija (في, متاعي, عندي…), dans la même proportion en dev et
  en held-out. Son effet vient du **style** montré à Whisper : darija en arabe, mots français en
  lettres latines, d'où presque deux fois plus de mots latins correctement transcrits.
- La **correction non destructive** (chiffres, codes de vol, `embarquement`, `retard`, `annulé`,
  `check-in` remis en lettres latines comme dans le corpus d'entraînement) ne change rien sur
  SLURP-TN, qui ne contient pas ce vocabulaire : elle ne dégrade pas, mais son gain sur de la vraie
  parole d'aéroport n'est pas mesuré.
- La détection de voix ne change presque pas le WER sur ces extraits propres ; dans l'application,
  elle évite que Whisper invente du texte quand l'enregistrement ne contient pas de parole.

## 11. Limites et licences

- Les vols sont simulés ; le corpus V2 est majoritairement construit à partir de templates et dialogues curés.
- La comparaison entre modèles STT porte sur 20 énoncés seulement. Le réglage du décodage, lui, est mesuré sur 593 énoncés held-out, mais le WER reste élevé (52,6 %) sur la parole réelle code-switchée.
- Le reranker est évalué hors ligne dans `rag.py` ; son activation dans l'API n'est pas établie par les informations disponibles.
- Les scores de génération rapportés concernent les templates, non l'agent LLM complet. Le fine-tuning Qwen présenté est un essai préliminaire.
- Fish Audio et OpenRouter nécessitent une connexion et des clés API. Les quotas et tarifs sont ceux des fournisseurs ; la démo dispose de mécanismes de repli.
- La licence globale du dépôt n'est pas précisée. Vérifier les licences respectives des corpus, modèles et documents avant redistribution ou usage commercial.

### Ressources

- [MARBERTv2](https://huggingface.co/UBC-NLP/MARBERTv2)
- [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small)
- [Whisper Small Tunisian Derja](https://huggingface.co/TheBiggyBang/whisper-small-tunisian-derja)
- [TuniSpeech](https://huggingface.co/TuniSpeech-AI/whisper-tunisian-dialect)
- [LinTO Tunisian ASR](https://huggingface.co/linagora/linto-asr-ar-tn-0.1)
- [SLURP-TN](https://huggingface.co/datasets/Elyadata/SLURP-TN)
- [Fish Audio — documentation](https://docs.fish.audio/)
- [OpenRouter — documentation](https://openrouter.ai/docs)

## 12. Développement et qualité

```bash
make dev            # pytest + ruff + deps légères
make test           # suite pytest (texte, dialogue, ASR, API)
make lint           # ruff check src tests scripts
make format         # ruff format
make api            # uvicorn --reload
```

- **Tests** : `tests/` couvre la normalisation/alignement BIO, le manager de
  dialogue, la correction ASR et un smoke test de l'API (santé, vols, RAG,
  repli sans clé LLM). Voir [CONTRIBUTING.md](CONTRIBUTING.md) pour installer
  l'environnement et la convention de commits.
- **CI** : `.github/workflows/ci.yml` exécute `ruff`, `compileall` et `pytest`
  sur Python 3.10 et 3.12 à chaque push / pull request.
- **Mode dégradé testé** : le service doit démarrer sans `data/raw/v2`, sans
  checkpoints et sans `OPENROUTER_API_KEY`. Les tests le vérifient explicitement.
- **Docker** : `docker compose up --build` construit une image `python:3.12-slim`
  avec le runtime texte/vols/RAG ; vérifiée avec `GET /health` et `POST /api/chat`.
- **Convention** : une seule évaluation sur le split test ; les choix
  d'hyperparamètres se font sur la validation.
