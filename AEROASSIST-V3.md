# AeroAssist — V3 Semantic Slot Generation

Additive patch. Requires your existing `src/transformer/{model.py,model_v2.py,train.py,train_v2.py,evaluate.py}`, the RAG integration and query expansion, and the Passenger Web archive already integrated. No V2 source files, data or weights are overwritten. Uses installed PyTorch, tokenizers and sacrebleu; no new dependencies. Run from the repository root using your working global Python.

## Windows PowerShell

```powershell
$env:PYTHONUTF8='1'
$OutputEncoding=[System.Text.UTF8Encoding]::new($false)
python -m unittest discover -s tests -p test_slots_v3.py -v
python -u -m src.transformer.train_v3 --smoke --threads 8
python -u -m src.transformer.train_v3 --epochs 10 --batch-size 32 --threads 8
python -u -m src.transformer.train_v3 --evaluate-only --threads 8
python -u -m src.transformer.inference_v3 'قداش نجم نهز معايا من كيلو في الكابينة؟' --scope airline:TU
python -m uvicorn src.passenger_web.v3_api:app --host 127.0.0.1 --port 8080
```

Model initialization: `models/aeroassist-transformer-v2-10k-adapted`. V3 output: `models/aeroassist-transformer-v3-slots`. Smoke output has suffix `-smoke`. For retries, supply `--output models/another-folder` and later use that folder for evaluation, CLI `--model-dir`, or `$env:AEROASSIST_V3_MODEL_DIR`. No resume support. Stop any previous Uvicorn process before launching V3.

Training reads 2,400 adaptation rows and a deterministic sample of 4,000 general training rows, with 300 adaptation and 300 general validation rows. It adds 69 atomic regular tokens, expands matching vocabulary-shaped tensors, preserves all existing token IDs and parameter entries, initializes new rows using the existing model constructor, and fine-tunes all parameters. The best checkpoint is selected using the average of both validation losses, with patience 4. The previously used test splits are only evaluated, not trained on. Since they have informed development, use a new independently collected test set for a final research claim.

V3 masks numeric strings, IDs and CamelCase identifiers in general contexts. For recognized two-class cabin policy formats, it normalizes fields and uses a small deterministic question classifier to constrain which semantic fields may be generated. The Transformer generates the sentence in Derja. It cannot emit raw numeric tokens in constrained generation; decoded text is checked before reference restoration, unknown and malformed slots are rejected, and requested cabin fields must appear in order. Conservative wording checks are not a complete semantic verifier. General references may still be wrongly selected. Unsupported document layouts, multi-intent questions, other languages, complex policy exceptions, retrieval errors, and natural questions outside the training distribution can still fail. The model is experimental; no production use or current travel-policy claims.

Evaluation saves baseline and V3 prediction reports for the same original 1,000 and cabin 300 synthetic test examples. V3 rejected outputs count as empty predictions; inspect rejection rate and actual answers, not only extra-values percentage. CLI returns internal slot text and validation reason in generation metadata. The existing RAG numerical verification remains active. A rejected prediction stays rejected; the frontend never substitutes invented travel information.

Verification at packaging time: all 13,000 rows from the two original data archives passed exact delexicalization/restoration, including all 3,000 typed cabin examples; 11 preprocessing unit tests passed. All added Python source compiled. The trained local checkpoints and exact local dependencies were not available here, so model warm-start, training, evaluation and live frontend were not executed. The smoke command checks the actual model compatibility on your machine. No predicted accuracy is promised.
