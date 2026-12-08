"""Fine-tune the existing pointer Transformer on document-style cabin policies."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from src.transformer import train as base
from src.transformer.train_v2 import PointerTransformer, evaluate_generation, generate

ROOT = base.ROOT
ADAPT = ROOT / 'data/training/derja_qa_cabin_adapt'
REPLAY = ROOT / 'data/training/derja_qa_10k'
SOURCE = ROOT / 'models/aeroassist-transformer-v2-10k-cpu'
OUTPUT = ROOT / 'models/aeroassist-transformer-v2-10k-adapted'


def read(folder, split):
    return [json.loads(line) for line in (folder / (split + '.jsonl')).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def load(folder):
    tok = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    cp = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    cfg = cp['config']
    if tok.get_vocab_size() != cfg['vocab_size']:
        raise ValueError('Tokenizer does not match checkpoint')
    model = PointerTransformer(**cfg)
    model.load_state_dict(cp['model_state'])
    return model, tok, cfg


def loader(rows, tok, batch, shuffle=False):
    return DataLoader(base.prepare_dataset(rows, tok), batch_size=batch,
                      shuffle=shuffle, collate_fn=base.collate_batch)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--evaluate-only', action='store_true')
    args = p.parse_args()
    if min(args.epochs, args.threads, args.batch_size) < 1:
        p.error('Numeric arguments must be positive')
    torch.set_num_threads(args.threads)
    torch.manual_seed(43)
    rng = random.Random(43)
    device = torch.device('cpu')
    if not args.evaluate_only:
        if (OUTPUT / 'model.pt').exists():
            raise FileExistsError(f'{OUTPUT} already contains a model; use --evaluate-only or rename that folder before retraining.')
        model, tok, cfg = load(SOURCE)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        tok.save(str(OUTPUT / 'tokenizer.json'))
        new_train = read(ADAPT, 'train')
        old_train = rng.sample(read(REPLAY, 'train'), len(new_train))
        new_val = read(ADAPT, 'validation')
        old_val = rng.sample(read(REPLAY, 'validation'), len(new_val))
        train_loader = loader(new_train + old_train, tok, args.batch_size, True)
        new_loader = loader(new_val, tok, args.batch_size)
        old_loader = loader(old_val, tok, args.batch_size)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, foreach=False)
        history = []
        best = math.inf
        print(f'Fine-tuning: {len(new_train)} new + {len(old_train)} replay; CPU threads={args.threads}', flush=True)
        for ep in range(1, args.epochs + 1):
            train_loss = base.run_epoch(model, train_loader, device, opt)
            new_loss = base.run_epoch(model, new_loader, device)
            old_loss = base.run_epoch(model, old_loader, device)
            score = (new_loss + old_loss) / 2
            if not math.isfinite(score):
                raise RuntimeError('Non-finite validation loss')
            history.append(dict(epoch=ep, train_loss=train_loss, cabin_validation_loss=new_loss, replay_validation_loss=old_loss, selection_score=score))
            print(f'Epoch {ep}/{args.epochs} | Train {train_loss:.4f} | Cabin val {new_loss:.4f} | Replay val {old_loss:.4f}', flush=True)
            if score < best:
                best = score
                torch.save({'config': cfg, 'model_state': model.state_dict()}, OUTPUT / 'model.pt')
                print('Best adapted checkpoint saved.', flush=True)
            write(OUTPUT / 'training_report.json', dict(source=str(SOURCE), best_selection_score=best, history=history, new_examples=len(new_train), replay_examples=len(old_train)))
        print('Training finished. Run with --evaluate-only to compare both checkpoints.', flush=True)
        return

    # Fixed evaluation sets, no gradient updates. Separate scores for each domain.
    for name, folder in [('baseline', SOURCE), ('adapted', OUTPUT)]:
        model, tok, _ = load(folder)
        for domain, dataset in [('cabin', ADAPT), ('original', REPLAY)]:
            rows = read(dataset, 'test')
            report = evaluate_generation(model, tok, rows, device)
            write(OUTPUT / f'{name}-{domain}-test.json', report)
            print(name, domain, json.dumps(report['metrics'], ensure_ascii=False), flush=True)
        # Real retrieved section from the diagnostic, excluded from adaptation data.
        context = ('HAND BAGGAGE\nYour hand baggage allowance and weight restrictions depend on the cabin in which you are traveling.\n'
                   '| Class | Allowance | Maximum weight |\n|---|---|---|\n| Business | 2 Pieces | 10 kg (overall weight) |\n'
                   '| Economy | 1 Piece | 8 Kg |\nTo be accepted in the cabin, your piece must measure no more than 115 cm (length + width + height), including handles, side pockets, and wheels.')
        questions = ['قداش نجم نهز معايا من كيلو في الكابينة؟', 'قداش وزن الباقاج في الكابينة في classe économique؟', 'في Business قداش الوزن الجملي في الكابينة؟', 'شنوة القياسات القصوى متاع باقاج الكابينة؟']
        for question in questions:
            print(json.dumps({'checkpoint': name, 'question': question, 'prediction': generate(model, tok, question, context, device)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
