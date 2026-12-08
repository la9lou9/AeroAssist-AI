"""Warm-start V3 from the adapted V2 checkpoint. No V2 files are modified."""
import argparse
import json
import math
import random
from pathlib import Path
import torch
from tokenizers import Tokenizer, AddedToken
from torch.utils.data import DataLoader
from src.transformer import train as base
from src.transformer.model_v2 import PointerTransformer
from src.transformer.slots_v3 import SLOTS, prepare
from src.transformer.inference_v3 import V3Generator, DEFAULT_MODEL_DIR

ROOT=base.ROOT
SOURCE=ROOT/'models/aeroassist-transformer-v2-10k-adapted'
CABIN=ROOT/'data/training/derja_qa_cabin_adapt'
GENERAL=ROOT/'data/training/derja_qa_10k'


def read(folder,split):
    return [json.loads(line) for line in (folder/(split+'.jsonl')).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def atomic_checkpoint(folder,cfg,model):
    tmp=folder/'model.pt.tmp'
    torch.save({'architecture':'semantic-slots-v3','config':cfg,'model_state':model.state_dict()},tmp)
    tmp.replace(folder/'model.pt')


def warm_start(source):
    tok=Tokenizer.from_file(str(source/'tokenizer.json'))
    cp=torch.load(source/'model.pt',map_location='cpu',weights_only=True)
    old=cp['config']['vocab_size']
    if tok.get_vocab_size()!=old: raise ValueError('Source vocabulary mismatch')
    old_ids={s:tok.token_to_id(s) for s in tok.get_vocab()}
    tok.add_tokens([AddedToken(s,normalized=False,special=False) for s in SLOTS])
    if any(tok.token_to_id(s)!=i for s,i in old_ids.items()): raise ValueError('Original token IDs changed')
    for s in SLOTS:
        i=tok.token_to_id(s)
        if i is None or i<old or tok.encode(s).ids!=[i] or tok.decode([i],skip_special_tokens=True)!=s:
            raise ValueError('Reference token failed roundtrip: '+s)
    cfg=dict(cp['config'],vocab_size=tok.get_vocab_size())
    model=PointerTransformer(**cfg)
    target=model.state_dict()
    old_state=cp['model_state']
    if set(target)!=set(old_state): raise ValueError('Checkpoint architecture differs from current PointerTransformer')
    expanded=[]
    for name,dst in target.items():
        src=old_state[name]
        if src.shape==dst.shape: dst.copy_(src)
        elif src.ndim>=1 and src.shape[0]==old and dst.shape[0]==cfg['vocab_size'] and src.shape[1:]==dst.shape[1:]:
            dst[:old].copy_(src)
            expanded.append(name)
        else: raise ValueError('Unexpected shape change: '+name)
    if not expanded: raise ValueError('No vocabulary parameters expanded')
    model.load_state_dict(target)
    print('Vocabulary:',old,'->',cfg['vocab_size'],'; expanded:',expanded,flush=True)
    return model,tok,cfg


def transform(rows):
    result=[]
    for r in rows:
        p=prepare(r['question'],r['context'])
        target=p.target(r['answer'])
        if p.restore(target)!=r['answer']:
            raise ValueError('Non-lossless transformation for '+r['id'])
        result.append(dict(r,question=p.question,context=p.context,answer=target))
    return result


def loader(rows,tok,batch,shuffle=False):
    data=base.prepare_dataset(transform(rows),tok)
    return DataLoader(data,batch_size=batch,shuffle=shuffle,collate_fn=base.collate_batch)


def evaluate_v3(gen,rows):
    from src.transformer.evaluate import normalize,extract_fact_values,calculate_metrics
    predictions=[]
    for i,r in enumerate(rows,1):
        result=gen.generate(r['question'],r['context'])
        expected=r['answer']; prediction=result['text']
        a=extract_fact_values(expected); b=extract_fact_values(prediction)
        predictions.append(dict(id=r['id'],category=r.get('category'),question=r['question'],context=r['context'],expected_answer=expected,prediction=prediction,
          exact_match=normalize(expected)==normalize(prediction),expected_values=sorted(a),predicted_values=sorted(b),
          fact_value_match=a==b,extra_values=sorted(b-a),missing_values=sorted(a-b),latency_ms=result['latency_ms'],
          validation_error=result['validation_error'],raw_slots=result['raw_slots']))
        if i%100==0: print(f'Evaluated {i}/{len(rows)}',flush=True)
    metrics=calculate_metrics(predictions)
    metrics['rejection_percent']=round(100*sum(bool(r['validation_error']) for r in predictions)/len(rows),4)
    return {'metrics':metrics,'predictions':predictions}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--replay',type=int,default=4000)
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--output',type=Path,default=DEFAULT_MODEL_DIR)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--evaluate-only',action='store_true')
    args=p.parse_args()
    if min(args.epochs,args.batch_size,args.threads,args.replay)<1 or args.lr<=0: p.error('Positive arguments required')
    torch.set_num_threads(args.threads);torch.manual_seed(42);rng=random.Random(42)
    output=args.output.with_name(args.output.name+'-smoke') if args.smoke else args.output
    device=torch.device('cpu')
    if args.evaluate_only:
        from src.transformer.train_v2 import evaluate_generation
        baseline=PointerTransformer(**torch.load(args.source/'model.pt',map_location='cpu',weights_only=True)['config'])
        cp=torch.load(args.source/'model.pt',map_location='cpu',weights_only=True);baseline.load_state_dict(cp['model_state']);baseline.eval()
        tok=Tokenizer.from_file(str(args.source/'tokenizer.json'))
        gen=V3Generator(output,args.threads);gen.load()
        for name,folder in [('cabin',CABIN),('original',GENERAL)]:
            rows=read(folder,'test')
            if args.smoke: rows=rows[:8]
            old=evaluate_generation(baseline,tok,rows,device);new=evaluate_v3(gen,rows)
            write(output/f'v2-{name}-test.json',old);write(output/f'v3-{name}-test.json',new)
            print('V2',name,json.dumps(old['metrics']),flush=True)
            print('V3',name,json.dumps(new['metrics']),flush=True)
        return
    if (output/'model.pt').exists(): raise FileExistsError(str(output)+' already exists. Use --evaluate-only or a different --output.')
    model,tok,cfg=warm_start(args.source)
    cabin_train=read(CABIN,'train');general_train=read(GENERAL,'train')
    replay=rng.sample(general_train,min(args.replay,len(general_train)))
    cabin_val=read(CABIN,'validation');general_val=rng.sample(read(GENERAL,'validation'),300)
    if args.smoke: cabin_train=cabin_train[:32];replay=replay[:32];cabin_val=cabin_val[:16];general_val=general_val[:16]
    train=loader(cabin_train+replay,tok,args.batch_size,True)
    val1=loader(cabin_val,tok,args.batch_size);val2=loader(general_val,tok,args.batch_size)
    output.mkdir(parents=True,exist_ok=True);tok.save(str(output/'tokenizer.json'))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01,foreach=False)
    history=[];best=math.inf;stale=0;epochs=2 if args.smoke else args.epochs
    print(f'V3: {len(cabin_train)} cabin + {len(replay)} replay; {len(train)} batches/epoch',flush=True)
    for ep in range(1,epochs+1):
        loss=base.run_epoch(model,train,device,opt)
        a=base.run_epoch(model,val1,device);b=base.run_epoch(model,val2,device);score=(a+b)/2
        if not math.isfinite(score): raise RuntimeError('Nonfinite validation loss')
        history.append(dict(epoch=ep,train_loss=loss,cabin_validation_loss=a,original_validation_loss=b,selection_score=score))
        print(f'Epoch {ep}/{epochs} | Train {loss:.4f} | Cabin val {a:.4f} | Original val {b:.4f}',flush=True)
        if score<best:
            best=score;stale=0;atomic_checkpoint(output,cfg,model);print('Best V3 saved',flush=True)
        else: stale+=1
        write(output/'training_report.json',dict(architecture='semantic-slots-v3',source=str(args.source),best_selection_score=best,history=history,train_cabin=len(cabin_train),train_replay=len(replay),smoke=args.smoke))
        if stale>=4:break
    print('V3 training finished:',output,flush=True)

if __name__=='__main__':main()
