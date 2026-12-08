"""V3 inference adapter, compatible with existing TransformerRAG."""
import argparse
import json
import time
from pathlib import Path
import torch
from tokenizers import Tokenizer
from src.transformer import train as base
from src.transformer.model_v2 import PointerTransformer
from src.transformer.slots_v3 import SLOTS, prepare

DEFAULT_MODEL_DIR = base.ROOT / 'models/aeroassist-transformer-v3-slots'

class V3Generator:
    def __init__(self, model_dir=None, threads=4):
        self.model_dir = Path(model_dir or DEFAULT_MODEL_DIR)
        self.threads = threads
        self.model = None
        self.tokenizer = None
        self.device = torch.device('cpu')

    def load(self):
        if self.model is not None:
            return
        torch.set_num_threads(self.threads)
        tok = Tokenizer.from_file(str(self.model_dir / 'tokenizer.json'))
        cp = torch.load(self.model_dir / 'model.pt', map_location='cpu', weights_only=True)
        if cp.get('architecture') != 'semantic-slots-v3':
            raise ValueError('Not a V3 checkpoint')
        cfg = cp['config']
        if tok.get_vocab_size() != cfg['vocab_size']:
            raise ValueError('Vocabulary mismatch')
        ids = {s: tok.token_to_id(s) for s in SLOTS}
        if None in ids.values() or len(set(ids.values())) != len(SLOTS):
            raise ValueError('Missing atomic references')
        for s,i in ids.items():
            if tok.encode(s).ids != [i] or tok.decode([i], skip_special_tokens=True) != s:
                raise ValueError('Reference does not round-trip: '+s)
        model = PointerTransformer(**cfg)
        model.load_state_dict(cp['model_state'])
        model.eval()
        # Block ordinary tokens containing decimal digits. Final restoration checks
        # the decoded sequence too, including Unicode digit sequences.
        bad = []
        for i in range(cfg['vocab_size']):
            if any(c.isdecimal() for c in tok.decode([i], skip_special_tokens=False)):
                bad.append(i)
        self.blocked = tuple(set(bad + [base.PAD,base.BOS,base.UNK]))
        self.slot_ids = ids
        self.tokenizer, self.model = tok, model
        self.config = cfg
        print('V3 loaded: '+str(self.model_dir), flush=True)

    def count_tokens(self, question, context):
        self.load()
        p = prepare(question, context)
        return len(self.tokenizer.encode(base.format_input({'question':p.question,'context':p.context})).ids)+2

    def fits(self, question, context):
        self.load()
        try:
            return self.count_tokens(question, context) <= self.config['max_src']
        except ValueError:
            return False

    @torch.no_grad()
    def generate(self, question, context):
        self.load()
        start = time.perf_counter()
        raw, answer, reason, count = '', '', None, 0
        refs = {}
        try:
            p = prepare(question, context)
            refs = p.mapping
            text = base.format_input({'question':p.question,'context':p.context})
            count = len(self.tokenizer.encode(text).ids)+2
            src = base.encode_text(self.tokenizer,text,self.config['max_src']).unsqueeze(0)
            memory, pad = self.model.encode(src)
            tokens = [base.BOS]
            allowed = set(p.required if p.required is not None else p.mapping)
            blocked = list(set(self.blocked) | {i for s,i in self.slot_ids.items() if s not in allowed})
            ended = False
            for _ in range(self.config['max_tgt']-1):
                tgt = torch.tensor([tokens],dtype=torch.long)
                scores = self.model.decode(tgt,memory,pad,src)[0,-1].clone()
                scores[blocked] = -torch.inf
                if not torch.isfinite(scores).any():
                    raise ValueError('No valid next token')
                nxt = scores.argmax().item()
                if nxt == base.EOS:
                    ended = True
                    break
                tokens.append(nxt)
            raw = self.tokenizer.decode(tokens,skip_special_tokens=True).strip()
            if not ended:
                raise ValueError('Decoder did not terminate')
            answer = p.restore(raw)
        except ValueError as exc:
            reason = str(exc)
        return {'text':answer,'raw_slots':raw,'references':refs,'validation_error':reason,
                'model':self.model_dir.name,'device':'cpu','input_tokens':count,
                'latency_ms':round((time.perf_counter()-start)*1000,2)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('question')
    parser.add_argument('--model-dir',default=str(DEFAULT_MODEL_DIR))
    parser.add_argument('--scope',action='append',default=None)
    parser.add_argument('--context',help='Optional literal context; otherwise use RAG')
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    gen=V3Generator(args.model_dir,args.threads)
    if args.context is not None:
        result=gen.generate(args.question,args.context)
    else:
        from src.rag.transformer_generation import TransformerRAG
        result=TransformerRAG(generator=gen).answer(args.question,top_k=3,scopes=args.scope)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
