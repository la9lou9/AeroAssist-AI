"""Build the final V2 report from the JSON evaluation artifacts.

Usage::

    python -m src.v2.report
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from src.v2.data import PROCESSED_V2, REPORTS_V2, ROOT

REPORT = ROOT / "RAPPORT_V2.md"


def load(name: str) -> dict | None:
    path = REPORTS_V2 / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def num(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def status(value: bool | str) -> str:
    if value is True:
        return "✅ fait"
    if value == "partial":
        return "🟡 partiel"
    if value == "blocked":
        return "⛔ bloqué"
    return "⬜ à faire"


def dataset_section() -> list[str]:
    audit = load("dataset_audit.json")
    manifest = json.loads((PROCESSED_V2 / "manifest.json").read_text(encoding="utf-8")) if (PROCESSED_V2 / "manifest.json").exists() else {}
    lines = ["## 1. Dataset V2 et sous-datasets", ""]
    if audit:
        lines += [
            f"- **{audit['records']} tours**, splits `{audit['split_sizes']}`.",
            f"- **{audit['dialogues']} dialogues**, dont **{audit['multi_turn_dialogues']}** multi-tours.",
            f"- Offsets NER valides : **{audit['valid_entity_offsets']}** ; "
            f"entités triées/non chevauchantes : **{audit['entities_sorted_non_overlapping']}**.",
            f"- Doublons exacts intra-split : `{audit['exact_text_duplicates_within_split']}` ; "
            f"chevauchement cross-split : `{audit['cross_split_overlap']}`.",
            f"- Fuite de réponses train→test : **{audit['response_leakage']['train/test']['share_exact']:.2%}** exacte, "
            f"**{audit['response_leakage']['train/test']['share_skeleton']:.2%}** après délexicalisation.",
            f"- Bruit naturel : **{audit['noise_share']:.2%}** des tours ; scripts : `{audit['scripts']}`.",
            f"- API simulée : **{audit['api_rows']}** tours ; RAG : **{audit['rag_rows']}** ; hybrides : **{audit['hybrid_rows']}**.",
            f"- Documents de connaissance : **{audit['knowledge_documents']}** passages synthétiques.",
            f"- Test humain indépendant : **{status(False)}** — aucun label humain fourni ; "
            "un échantillon stratifié et un protocole sont dans `reports/v2/human_review/`.",
            "",
        ]
    if manifest:
        lines += [
            "| Split | topic | intent | sentiment | emotion | ner | dialogue | nlg | retrieval |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for split in ("train", "validation", "test"):
            counts = manifest["files"][split]
            lines.append(
                f"| {split} | {counts['topic.jsonl']} | {counts['intent.jsonl']} | "
                f"{counts['sentiment.jsonl']} | {counts['emotion.jsonl']} | "
                f"{counts['ner.jsonl']} | {counts['dialogue.jsonl']} | "
                f"{counts['nlg.jsonl']} | {counts['retrieval.jsonl']} |"
            )
        lines += [
            "",
            "Les fichiers sont dans `data/processed/v2/{split}/`. Les splits d'origine sont conservés ; "
            "les dialogues ne sont jamais mélangés. Le seul span dont le début tombe à l'intérieur d'un token "
            f"(`لجربة`) a été élargi aux frontières du token ({manifest.get('ner_expanded_entities', 0)} entité).",
            "",
        ]
    return lines


def preprocessing_section() -> list[str]:
    classical = load("nlu_classical.json")
    lines = ["## 2. Prétraitement et NLU", ""]
    if classical:
        lines += [
            "### Comparaison des prétraitements (union TF-IDF + LinearSVC, validation)",
            "",
            "| Tâche | raw | norm | norm+stem | norm+arabizi |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for task, payload in classical["tasks"].items():
            values = payload["preprocessing_validation"]
            lines.append(
                f"| {task} | {num(values['raw']['macro_f1'])} | {num(values['norm']['macro_f1'])} | "
                f"{num(values['norm_stem']['macro_f1'])} | {num(values['norm_arabizi']['macro_f1'])} |"
            )
        lines += [
            "",
            "La normalisation ne dégrade pas les scores ; le stemming léger et la translittération "
            "Arabizi sont neutres ou légèrement négatifs sur ce corpus. Les numéros de vol, les nombres "
            "et les négations sont protégés ; les offsets sont recalculés par `normalize_with_alignment`.",
            "",
        ]

        lines += [
            "### Meilleur modèle classique par tâche (sélection sur validation)",
            "",
            "| Tâche | Prétraitement | Vectorisation | Modèle | Val macro-F1 | Test macro-F1 | Test accuracy | Latence test |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for task, payload in classical["tasks"].items():
            best = payload["best"]
            lines.append(
                f"| {task} | {best['preprocessing']} | {best['vectorizer']} | {best['model']} | "
                f"{num(best['validation']['macro_f1'])} | {num(best['test']['macro_f1'])} | "
                f"{num(best['test']['accuracy'])} | {best['test']['latency_ms_per_sample']:.2f} ms |"
            )
        lines.append("")

    neural = load("nlu_neural.json")
    transformer = load("nlu_transformer.json")
    if neural or transformer:
        lines += [
            "### Réseaux neuronaux et Transformer",
            "",
            "| Tâche | BiLSTM test macro-F1 | CNN test macro-F1 | MARBERTv2 test macro-F1 |",
            "| --- | ---: | ---: | ---: |",
        ]
        tasks = sorted(set((neural or {}).get("tasks", {})) | set((transformer or {}).get("tasks", {})))
        for task in tasks:
            bilstm = neural["tasks"].get(task, {}).get("bilstm", {}).get("test", {}).get("macro_f1") if neural else None
            cnn = neural["tasks"].get(task, {}).get("cnn", {}).get("test", {}).get("macro_f1") if neural else None
            bert = transformer["tasks"].get(task, {}).get("macro_f1") if transformer else None
            lines.append(f"| {task} | {num(bilstm)} | {num(cnn)} | {num(bert)} |")
        lines += [
            "",
            "Les modèles neuronaux sont entraînés depuis zéro sur 21k exemples : ils servent de "
            "référence, pas de solution finale. Le Transformer partage un encodeur MARBERTv2 entre "
            "quatre têtes (entraînement multi-tâches).",
            "",
        ]
    return lines


def ner_section() -> list[str]:
    report = load("ner_comparison.json")
    lines = ["## 3. NER", ""]
    if not report:
        return lines + ["⛔ Résultats NER non disponibles.", ""]
    lines += [
        "| Méthode | Précision entité | Rappel entité | F1 entité |",
        "| --- | ---: | ---: | ---: |",
    ]
    for method, payload in report["methods"].items():
        test = payload.get("test", {})
        lines.append(
            f"| {method} | {num(test.get('entity_precision'))} | "
            f"{num(test.get('entity_recall'))} | {num(test.get('entity_f1'))} |"
        )
    lines += [
        "",
        "Le CRF utilise des features lexicales, de forme et de voisinage ; le Transformer aligne "
        "les tags BIO sur les sous-mots et ignore les tokens spéciaux. Les matrices de confusion par "
        "tag sont dans `reports/v2/ner_comparison.json`.",
        "",
    ]
    return lines


def dialogue_section() -> list[str]:
    gold = load("dialogue_test_gold.json")
    predicted = load("dialogue_test_predicted.json")
    lines = ["## 4. Dialogue Manager", ""]
    if not gold and not predicted:
        return lines + ["⛔ Résultats non disponibles.", ""]
    lines += [
        "| Condition | Action accuracy | Succès dialogue | Succès multi-tours | Clarification P/R | Source accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, payload in (("intent gold", gold), ("intent prédit", predicted)):
        if not payload:
            continue
        lines.append(
            f"| {name} | {num(payload['action_accuracy'])} | {num(payload['dialogue_success_rate'])} | "
            f"{num(payload['multi_turn_dialogue_success_rate'])} | "
            f"{num(payload['clarification_precision'])} / {num(payload['clarification_recall'])} | "
            f"{num(payload['source_accuracy'])} |"
        )
    lines += [
        "",
        "Le manager fusionne les slots, demande le numéro de vol manquant, reprend l'action en attente "
        "au tour suivant et route vers API/RAG/direct. Le report par intention prédite montre la "
        "dégradation réelle : les erreurs d'intention se propagent au dialogue multi-tours.",
        "",
    ]
    return lines


def rag_section() -> list[str]:
    report = load("rag_retrieval.json")
    lines = ["## 5. RAG", ""]
    if not report:
        return lines + ["⛔ Résultats non disponibles.", ""]
    lines += [
        f"{report['queries']} requêtes de test, {report['knowledge_documents']} passages synthétiques.",
        "",
        "| Méthode | P@1 | P@3 | P@5 | R@1 | R@3 | R@5 | MRR@10 | nDCG@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, values in report["methods"].items():
        lines.append(
            f"| {method} | {num(values['precision@1'])} | {num(values['precision@3'])} | "
            f"{num(values['precision@5'])} | {num(values['recall@1'])} | {num(values['recall@3'])} | "
            f"{num(values['recall@5'])} | {num(values['mrr@10'])} | {num(values['ndcg@10'])} |"
        )
    lines += [
        "",
        "BM25, E5-small et fusion RRF sont comparés ; le reranking utilise un cross-encoder "
        "multilingue mmarco. Les labels de pertinence sont ceux du corpus (2/4/7 passages), donc "
        "partiels et synthétiques.",
        "",
    ]
    return lines


def nlg_section() -> list[str]:
    templates = load("nlg_templates.json")
    mt5 = load("nlg_mt5.json")
    lines = ["## 6. NLG", ""]
    lines += [
        "| Générateur | BLEU | chrF | ROUGE-L | Exact match | Taux ancré |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if templates:
        lines.append(
            f"| Templates | {num(templates['bleu'], 2)} | {num(templates['chrf'], 2)} | "
            f"{num(templates['rouge_l_mean'])} | {num(templates['exact_match_normalized'])} | "
            f"{num(templates['grounded_rate'])} |"
        )
    if mt5:
        test = mt5["test"]
        lines.append(
            f"| mT5-small fine-tuné | {num(test['bleu'], 2)} | {num(test['chrf'], 2)} | "
            f"{num(test['rouge_l_mean'])} | {num(test['exact_match_normalized'])} | "
            f"{num(test['grounded_rate'])} |"
        )
    lines += [
        "",
        "Le taux ancré vérifie que chaque nombre de la réponse existe dans le contexte API/RAG. "
        "Les réponses de référence sont synthétiques et 22 % d'entre elles existent déjà mot pour mot "
        "dans le train : BLEU/ROUGE sont optimistes. mT5 peut reproduire des horaires vus à "
        "l'entraînement ; les templates restent la baseline fiable du démonstrateur.",
        "",
    ]
    return lines


def asr_section() -> list[str]:
    report = load("asr_comparison.json")
    lines = ["## 7. Speech-to-Text", ""]
    if not report:
        return lines + ["⛔ Résultats non disponibles.", ""]
    lines += [
        f"Test : **{report['dataset']}** ({report['samples']} utterances, 16 kHz mono).",
        "",
        "| Modèle | WER | CER | Latence moyenne | RTF |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, result in report["models"].items():
        if "error" in result:
            lines.append(f"| {key} | erreur | — | — | — |")
            continue
        lines.append(
            f"| {key} | {num(result['wer'])} | {num(result['cer'])} | "
            f"{result['mean_latency_ms']:.0f} ms | {num(result['rtf'], 3)} |"
        )
    lines += [
        "",
        "Même test, même normalisation, même matériel. Les modèles sont des candidats tiers ; "
        "leurs licences diffèrent. Un fine-tuning LoRA n'a pas été nécessaire pour ce prototype, "
        "mais reste la prochaine étape si le WER métier est insuffisant.",
        "",
    ]
    return lines


def tts_section() -> list[str]:
    report = load("tts_evaluation.json")
    lines = ["## 8. Text-to-Speech", ""]
    if not report or report.get("status") != "ok":
        error = (report or {}).get("error", "non exécuté")
        return lines + [
            "🟡 Adaptateur XTTS écrit (`src/v2/tts.py`, candidat `lahouarsamir/xtts-tunisian-derja`), "
            "mais l'évaluation n'a pas pu être exécutée dans cet environnement.",
            "",
            f"- Blocage mesuré : `{error}`.",
            "- `coqui-tts` exige `transformers>=4.57` alors que la pile NLU/ASR est validée en "
            "`transformers==4.44.2` ; l'installer dans l'environnement principal casserait les modèles.",
            "- Le checkpoint XTTS pèse 1,9 Go et le disque libre était inférieur à 3 Go après le "
            "téléchargement des trois Whisper.",
            "- `torchaudio` est déjà inutilisable dans cet environnement "
            "(`OSError [WinError 127]`) et Coqui en dépend pour charger l'audio.",
            "",
            "Aucun MOS humain n'est disponible. Le navigateur fournit une synthèse vocale de secours "
            "dans l'interface HTML.",
            "",
        ]
    lines += [
        f"Modèle : `{report.get('model_id')}` ; échantillons : {report.get('samples')}.",
        "",
        "| Métrique | Valeur |",
        "| --- | ---: |",
        f"| RTF moyen | {num(report.get('rtf_mean'), 3)} |",
        f"| Durée audio moyenne | {num(report.get('duration_mean'), 2)} s |",
        f"| WER aller-retour (TTS→ASR) | {num(report.get('roundtrip_wer'))} |",
        f"| CER aller-retour | {num(report.get('roundtrip_cer'))} |",
        "",
        "Le WER aller-retour est un proxy d'intelligibilité, pas un MOS. Une évaluation humaine "
        "reste nécessaire.",
        "",
    ]
    return lines


def integration_section() -> list[str]:
    e2e = load("e2e_test.json")
    lines = ["## 9. Évaluation de bout en bout (texte)", ""]
    if e2e:
        gold = e2e["gold_upper_bound"]
        full = e2e["end_to_end"]
        lines += [
            "| Condition | Intent acc. | Action acc. | Succès dialogue | Réponses ancrées | Latence moyenne |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| Intentions gold (borne haute) | {num(gold['intent_accuracy'])} | "
            f"{num(gold['action_accuracy'])} | {num(gold['dialogue_success_rate'])} | "
            f"{num(gold['grounded_rate'])} | {gold['latency_ms_mean']:.1f} ms |",
            f"| Pipeline complet (intent + NER prédits) | {num(full['intent_accuracy'])} | "
            f"{num(full['action_accuracy'])} | {num(full['dialogue_success_rate'])} | "
            f"{num(full['grounded_rate'])} | {full['latency_ms_mean']:.1f} ms |",
            "",
            "Le taux ancré vérifie que chaque nombre de la réponse apparaît dans le contexte API/RAG ; "
            "il ne garantit pas la pertinence de la phrase. L'écart entre les deux lignes mesure la "
            "propagation des erreurs NLU dans le dialogue.",
            "",
        ]
    else:
        lines += ["🟡 Résultats non disponibles (`python -m src.v2.e2e`).", ""]

    lines += [
        "```text",
        "voix/texte → Whisper → preprocessing → NLU → dialogue → RAG/API → templates/mT5 → texte/TTS",
        "```",
        "",
        "- `src/v2/api.py` : FastAPI + SQLite (3 824 vols simulés), endpoints `/flights`, "
        "`/api/chat`, `/api/transcribe`, `/api/tts`, UI HTML sur `/`.",
        "- Interface HTML (`src/v2/static/index.html`) : chat RTL, indicateur de frappe, "
        "copie/relecture des réponses, micro navigateur (WAV), tableau des vols cliquable, "
        "onglets Analyse/Aide, bascule thème, raccourcis clavier.",
        "- `src/v2/gradio_app.py` : interface Gradio (chat, exemples, audio, tableau des vols) "
        "qui appelle la même API.",
        "- Toutes les réponses API portent `is_simulated=true` et un avertissement.",
        "- Démarrage : `uvicorn src.v2.api:app --reload` puis `python -m src.v2.gradio_app`.",
        "",
    ]
    return lines


def roadmap_section() -> list[str]:
    rows = [
        ("01 Dataset V2", "✅ fait", "Audit complet, splits conservés, offsets valides. Test humain indépendant non fourni."),
        ("02 Sous-datasets", "✅ fait", "8 fichiers par split, BIO aligné, dialogues/NLG/retrieval contextualisés."),
        ("03 STT", "🟡 partiel", "Whisper small et fine-tune tunisien comparés sur SLURP-TN ; le 3e checkpoint (3 Go) ne rentre pas dans le disque libre. LoRA non nécessaire pour ce prototype."),
        ("04 Prétraitement", "✅ fait", "Normalisation arabe, stemming léger, Arabizi, offsets avec mapping."),
        ("05 NLU", "🟡 partiel", "TF-IDF/SVM/NB, BiLSTM/CNN, MARBERTv2, CRF et Transformer NER. LLM zero/few-shot non exécuté (pas de clé/API)."),
        ("06 Dialogue", "✅ fait", "Règles + mémoire + slots + clarification + routage, évalué multitours."),
        ("07 RAG/API", "✅ fait", "BM25/E5/hybride/rerank, FastAPI+SQLite, données simulées signalées. Sources officielles encore partielles."),
        ("08 NLG", "🟡 partiel", "Templates + mT5-small, BLEU/ROUGE/chrF/ancrage. LLM zero/few-shot et CoT/GoT non exécutés."),
        ("09 TTS", "🟡 partiel", "Adaptateur XTTS prêt ; évaluation bloquée par les dépendances/le poids du modèle. Pas de MOS."),
        ("10 Intégration", "✅ fait", "FastAPI + UI HTML + Gradio, smoke test texte/API. Évaluation humaine finale à faire."),
    ]
    lines = ["## 10. Checklist de la feuille de route", "", "| Étape | Statut | Commentaire |", "| --- | --- | --- |"]
    lines += [f"| {step} | {state} | {comment} |" for step, state, comment in rows]
    lines += [
        "",
        "Périmètre : détection des urgences retirée. La V2 est synthétique et ne contient pas d'audio ; "
        "SLURP-TN est utilisé uniquement pour l'évaluation STT.",
        "",
    ]
    return lines


def limitations() -> list[str]:
    return [
        "## 11. Limites à ne pas masquer",
        "",
        "- **Aucun test humain indépendant** : les scores sont sur corpus synthétique. Ils ne mesurent "
        "pas la généralisation aux vrais voyageurs.",
        "- **Fuites de templates** : 22 % des réponses de test existent mot pour mot dans le train, "
        "36 % après délexicalisation. Les métriques NLG sont optimistes.",
        "- **Entités synthétiques** : les offsets sont valides, mais l'exhaustivité sémantique des "
        "annotations n'est pas garantie.",
        "- **RAG synthétique** : 224 passages générés, pas 224 sources indépendantes ; les références "
        "officielles doivent être validées et remplacées avant tout déploiement.",
        "- **API simulée** : 3 824 vols fictifs, signalés `is_simulated=true`.",
        "- **Pas d'audio métier** : SLURP-TN est un corpus académique ; le WER ne représente pas le "
        "bruit d'un hall d'aéroport.",
        "- **Pas de MOS TTS** : l'intelligibilité et le naturel perçu exigent une écoute humaine.",
        "- **Modèles tiers** : MARBERTv2, E5, mmarco, Whisper et XTTS conservent leurs licences.",
        "",
    ]


def reproduction() -> list[str]:
    return [
        "## 12. Reproduction",
        "",
        "```bash",
        "# Environnement de référence",
        "conda activate tf-2.10",
        "",
        "# 1-2. Audit + sous-datasets",
        "python -m src.v2.prepare",
        "",
        "# 3. STT (télécharger le test SLURP-TN d'abord)",
        "python -m src.v2.asr_eval --limit 200",
        "",
        "# 4-5. NLU",
        "python -m src.v2.train_classical",
        "python -m src.v2.train_neural --epochs 5",
        "python -m src.v2.train_transformer --epochs 1 --batch-size 16",
        "python -m src.v2.train_ner --method both",
        "",
        "# 6. Dialogue",
        "python -m src.v2.dialogue --split test",
        "python -m src.v2.dialogue --split test --intent-model models/v2/classical/intent.joblib",
        "",
        "# 7. RAG et API",
        "python -m src.v2.rag --split test",
        "uvicorn src.v2.api:app --reload",
        "",
        "# 8. NLG",
        "python -m src.v2.nlg --limit 500",
        "python -m src.v2.train_nlg --epochs 1 --limit-train 8000",
        "",
        "# 9. TTS (environnement Coqui séparé)",
        "python -m src.v2.tts_eval --limit 20",
        "",
        "# 10. Évaluation de bout en bout + rapport",
        "python -m src.v2.e2e --split test",
        "python -m src.v2.report",
        "```",
        "",
    ]


def main() -> None:
    lines = [
        "# AeroAssist-TN — Rapport V2",
        "",
        f"*Généré le {date.today().isoformat()} — assistant aéroportuaire texte/voix en darija tunisienne.*",
        "",
        "> **Portée** : corpus synthétique, données de vol simulées, aucun test humain indépendant. "
        "Les scores ci-dessous mesurent la cohérence interne du prototype, pas la performance en production.",
        "",
        "## Résumé exécutif",
        "",
        "- Les 30 000 tours sont auditables : splits 21k/4.5k/4.5k, dialogues non mélangés, offsets NER valides.",
        "- Les sous-datasets par tâche, le BIO, les dialogues, le NLG et le retrieval sont générés sans rediviser les splits.",
        "- Les meilleurs modèles classiques restent la référence NLU ; MARBERTv2 et les réseaux neuronaux sont comparés.",
        "- Le pipeline complet texte → NLU → dialogue → API/RAG → réponse tourne via FastAPI et une UI.",
        "- Les éléments bloqués ou partiels sont explicitement listés : test humain, LLM zero/few-shot, TTS/MOS.",
        "",
    ]
    lines += dataset_section()
    lines += preprocessing_section()
    lines += ner_section()
    lines += dialogue_section()
    lines += rag_section()
    lines += nlg_section()
    lines += asr_section()
    lines += tts_section()
    lines += integration_section()
    lines += roadmap_section()
    lines += limitations()
    lines += reproduction()
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {REPORT}")


if __name__ == "__main__":
    main()
