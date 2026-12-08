# AeroAssist-TN SFT — constructeur de 6 000 exemples

Ce ZIP contient un **constructeur**, pas un corpus final de 6 000 exemples. Le téléchargement des données publiques et les fichiers V2 originaux n'étaient pas accessibles lors de la préparation. Les 184 exemples fournis dans airport_seed sont synthétiques (149 train, 16 validation, 19 test), sans validation humaine. Ne pas les présenter comme données humaines.

## Windows — lancement
1. Décompresser ce ZIP.
2. Double-cliquer sur `BUILD_WINDOWS.bat` (Python 3.10+ et Internet nécessaires).
3. Coller le chemin absolu du dossier de ton projet `data\processed\v2`, contenant `train\nlg.jsonl`, `validation\nlg.jsonl`, `test\nlg.jsonl`. Ne pas mettre de guillemets.
4. Si toutes les conditions sont satisfaites, le dossier `output` contiendra `train.jsonl` (6000), `validation.jsonl` (500), `test.jsonl` (500), les fichiers de provenance, `audit.json` et `human_review.csv`. Si le filtre ne trouve pas assez de données, il s'arrête : pas de remplissage artificiel.

Alternative : `python -m pip install datasets` puis `python build.py --v2 "C:\chemin\data\processed\v2"`. Pour utiliser des corpus déjà téléchargés : options `--qa-local` et `--rail-local` (.jsonl ou .parquet). Choisir un nouveau dossier avec `--out` si nécessaire.

## Sources
- https://huggingface.co/datasets/Syrinesmati/tunisian-question-response-dataset : CC BY 4.0, exemples synthétiques avec revue humaine déclarée par l'auteur. Utilisation du train seulement ; filtre de qualité heuristique, pas une validation factuelle.
- https://huggingface.co/datasets/samfatnassi/Tunisian-Railway-Dialogues : CC BY 4.0 annoncé par le déposant ; transcriptions ferroviaires historiques dérivées de TuDiCOI. Vérifier les conditions du corpus d'origine avant redistribution. Citation : M. Graja, M. Jaoua, L. Hadrich Belguith, Statistical Framework with Knowledge Base Integration for Robust Speech Understanding of the Tunisian Dialect, IEEE/ACM TASLP, 2015.
- AeroAssist V2 : données synthétiques fournies par l'utilisateur sur son PC. Les faits métier doivent être ancrés dans le contexte fourni, pas mémorisés.

## Utilisation
Importer `output/train.jsonl` dans Unsloth Studio (format messages, SFT). Garder validation/test hors entraînement. Vérifier les longueurs avec le tokenizer Qwen avant de fixer le contexte. Examiner manuellement les exemples dans human_review.csv et les dialogues complets avant entraînement. Le filtre ne garantit ni l'authenticité linguistique, ni l'absence de paraphrases inter-split, ni la véracité des réponses. La structure du V2 est déduite du rapport, adapter la fonction airport() si les noms de champs réels diffèrent. L'assemblage complet n'a pas été testé sur les sources brutes ; les proportions sont des cibles, pas des résultats mesurés. Aucune validation native n'a été réalisée ici.
