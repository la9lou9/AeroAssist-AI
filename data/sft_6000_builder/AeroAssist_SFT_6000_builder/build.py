#!/usr/bin/env python3
"""Build a 6000-row SFT training candidate from original sources, without generated padding."""
import argparse, collections, hashlib, json, random, re, unicodedata, pathlib, csv, sys
from difflib import SequenceMatcher
ROOT=pathlib.Path(__file__).resolve().parent
QA='Syrinesmati/tunisian-question-response-dataset'
RAIL='samfatnassi/Tunisian-Railway-Dialogues'
SYS='إنت AeroAssist-TN، معاون في المطار. جاوب بالدارجة التونسية بطريقة واضحة ومختصرة. ما تخترعش معلومات على الفولات ولا قوانين السفر. كان معلومة أساسية ناقصة اسأل عليها، وكان ما عندكش داتا قولها.'
LANG_SYS='جاوب بالدارجة التونسية بطريقة طبيعية ومفهومة.'
RAIL_SYS='الحوار هذا من أرشيف محطة القطار، موش معلومات محيّنة. جاوب بالدارجة التونسية حسب سياق الحوار.'

def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return [json.loads(l) for l in f if l.strip()]
def write(p, rows):
    p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
def clean(s):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',str(s))).strip()
def norm(s):
    s=clean(s).lower().translate(str.maketrans('أإآى','اااي'))
    s=re.sub(r'[\u064b-\u065f\u0640]','',s)
    return re.sub(r'[^\w]+',' ',s).strip()
def textv(v):
    if isinstance(v,str): return v.strip()
    if isinstance(v,(list,dict)) and v: return json.dumps(v,ensure_ascii=False,sort_keys=True)
    return ''
def first(r,keys):
    for k in keys:
        if k in r and textv(r[k]): return textv(r[k])
    return ''
def msg(role,content): return {'role':role,'content':content}
def canonical(ms):
    turns=[]; systems=[]
    for m in ms:
        role=m.get('role'); content=m.get('content')
        if not isinstance(content,str) or not content.strip(): continue
        if role=='system' and not turns: systems.append(content.strip()); continue
        if role not in ('user','assistant'): return []
        if turns and turns[-1]['role']==role: turns[-1]['content']+='\n'+content.strip()
        else: turns.append(msg(role,content.strip()))
    if turns and turns[0]['role']=='assistant': turns.pop(0)
    if turns and turns[-1]['role']=='user': turns.pop()
    if len(turns)<2: return []
    return ([msg('system','\n\n'.join(systems))] if systems else [])+turns

def key(r):
    return norm(' '.join(m['content'] for m in r['messages'] if m['role']=='user'))
def target(r): return norm(' '.join(m['content'] for m in r['messages'] if m['role']=='assistant'))
def row(ms,source,idx,category,origin,**extra):
    ms=canonical(ms)
    if not ms: return None
    if len(' '.join(m['content'] for m in ms))>6000: return None
    if not re.search('[\u0600-\u06ff]',ms[-1]['content']): return None
    return dict(messages=ms,source=source,source_id=str(idx),category=category,origin=origin,**extra)

def airport(r,i,split):
    if isinstance(r.get('messages'),list):
        ms=r['messages']
        return row(ms,'AeroAssist V2',f'{split}:{i}',str(r.get('intent','airport')),'synthetic_project',scenario_id=r.get('dialogue_id',r.get('scenario_id')))
    q=first(r,['question','text_raw','user_text','text','query','instruction','utterance','input'])
    a=first(r,['response','response_text','reference_response','gold_response','answer','target','output','reply','response_ref','reference','target_response','gold_answer','expected_response'])
    if not q or not a: return None
    # Do not treat dialogue action labels as response text. Only nlg.jsonl is read.
    ctx={k:r[k] for k in ['context','api_context','rag_context','api_result','rag_results','retrieved_context','knowledge_context','api_data','rag_passages','context_api','context_rag','documents','facts'] if k in r and r[k] not in (None,[],{},'')}
    if not ctx: return None # no ungrounded original factual answers
    history=r.get('history',r.get('dialogue_history',[]))
    ms=[msg('system',SYS+'\nDonnées de contexte V2 (source projet synthétique, pas des informations temps réel):\n'+json.dumps(ctx,ensure_ascii=False,sort_keys=True))]
    if isinstance(history,list):
        for h in history:
            if isinstance(h,dict) and h.get('role') in ('user','assistant') and isinstance(h.get('content'),str): ms.append(msg(h['role'],h['content']))
    ms += [msg('user',q),msg('assistant',a)]
    return row(ms,'AeroAssist V2',f'{split}:{i}',str(r.get('intent','airport')),'synthetic_project',scenario_id=r.get('dialogue_id',r.get('scenario_id')))

# Basic heuristic only; not proof of dialect quality or fact verification.
TN=re.compile(r'شنو|كيفاش|علاش|برش|متاع|تنجم|نجم|يلزم|توا|تو\b|موش|مش|باهي|فما|ثم[ةه]|يعيشك|خاطر|هك|قداش|وين|وقتاش|بربي|بالله|زوز|هذي|هاذ|مانيش|مانجم|نحب|تحب|باش|ڨ')
MSA=re.compile(r'يرجى|ينبغي|يتعين|يمكنك|بإمكانك|يتوجب|يرجى التواصل')
RISK=re.compile(r'طبيب|دواء|مرض|سرطان|انتحار|قانون|فيزا|تأشيرة|ضريبة|استثمار|انتخابات|جرعة|سلاح|مخدر|كحول|قرض|بنك|حامل|حمل|اكتئاب|علاج|طيران|طيارة|مطار|جواز|باسبور|ديوانة|سفارة|سفر|حجز|تذكرة|تكي|موعد|ري[تط]ار|فول|vol\b|visa|airport|flight|passport|bagage',re.I)
NUM=re.compile(r'\d|[٠-٩]|مليون|آلاف|ألف|لاف|دينار|مليم|فرنك|سوم|بقداش|ثمن|ماضي|ساع[ةه]|دقايق|درجين|نص|ربع|خمس|ست[ةه]|سبع|ثمان|تسع|عشر|حداش|ثناش|طناش|ثلاث|أربع|اربع|زوز|مائة|مية|ميا')

def qa_candidates(ds):
    for i,r in enumerate(ds):
        q=clean(r.get('instruction','')); a=clean(r.get('response','')); c=r.get('category','')
        if c not in ('everyday_conversation','task_oriented','storytelling','opinions_recommendations','cultural_knowledge'): continue
        if not 3<=len(q.split())<=80 or not 5<=len(a.split())<=100: continue
        if RISK.search(q+' '+a) or not TN.search(a) or MSA.search(a) or re.search(r'https?://|\b\S+@\S+\.\S+\b',q+' '+a): continue
        r2=row([msg('system',LANG_SYS),msg('user',q),msg('assistant',a)],QA,i,c,'synthetic_upstream_review_reported',license='CC-BY-4.0')
        if r2: yield r2

def rail_candidates(ds):
    for i,r in enumerate(ds):
        ms=canonical(r.get('messages',[])); turns=[m for m in ms if m['role']!='system']
        if not turns: continue
        # Only keep short non-factual clarification or acknowledgement targets; no archived prices/times.
        for j in range(len(turns)-1,0,-2):
            a=turns[j]['content']; q=turns[j-1]['content']
            if not 1<=len(a.split())<=20 or NUM.search(a): continue
            if not re.search(r'[؟?]|شنو|وين|وقتاش|أنهي|انهي|تحب|تقصد|تفضل|مرحبا|سلام|يعيشك|شكرا',a): continue
            if re.search(r'يخرج|يوصل|يمشي|يسكر|موجود|مواقيت|بلاش|ما فم|ما ثم|فما|ثم[ةه]',a): continue
            # A short preceding context may retain historical details but is explicitly an archive.
            hist=turns[max(0,j-3):j+1]
            if hist[0]['role']!='user': continue
            r2=row([msg('system',RAIL_SYS)]+hist,RAIL,f'{i}:{j}','historical_dialogue_clarification','published_human_transcript',license='CC-BY-4.0')
            if r2: yield r2; break

def main():
    p=argparse.ArgumentParser(); p.add_argument('--v2',type=pathlib.Path,required=True,help='Path to data/processed/v2 (contains train/nlg.jsonl)'); p.add_argument('--out',type=pathlib.Path,default=ROOT/'output'); p.add_argument('--qa-local',type=pathlib.Path); p.add_argument('--rail-local',type=pathlib.Path); p.add_argument('--seed',type=int,default=42); args=p.parse_args()
    rng=random.Random(args.seed); o=args.out
    if o.exists() and any(o.iterdir()): raise SystemExit('Output is not empty. Choose a new --out directory.')
    paths={s:args.v2/s/'nlg.jsonl' for s in ('train','validation','test')}
    for s,f in paths.items():
        if not f.exists(): raise SystemExit(f'Missing {f}; use the V2 processed directory, not the report.')
    original={s:read(f) for s,f in paths.items()}
    print('V2 fields:',list(original['train'][0]) if original['train'] else [])
    v2={s:[v for i,r in enumerate(rs) if (v:=airport(r,i,s))] for s,rs in original.items()}
    print('V2 accepted before dedup:',{s:len(x) for s,x in v2.items()})
    if len(v2['train'])<3500 or not v2['validation'] or not v2['test']:
        raise SystemExit('Too few grounded V2 rows. Inspect schema and map fields in airport(); do not fabricate data.')
    # Upstream training split only; no benchmark ingestion.
    if not (args.qa_local and args.rail_local):
        from datasets import load_dataset
    def load(local,repo):
        from datasets import load_dataset
        if local:
            if local.suffix=='.jsonl': return read(local)
            return load_dataset('parquet' if local.suffix=='.parquet' else 'json',data_files=str(local),split='train')
        return load_dataset(repo,split='train')
    qa=list(qa_candidates(load(args.qa_local,QA))); rail=list(rail_candidates(load(args.rail_local,RAIL)))
    seed={s:read(ROOT/'airport_seed'/f'{s}.jsonl') for s in ('train','validation','test')}
    print('Candidates:',len(qa),'QA,',len(rail),'rail,',len(seed['train']),'starter')
    # Keep original V2 validation/test and starter split groups. Block matching user text,
    # matching normalized response, and explicit same-scenario identifiers across splits.
    seen_q=set(); seen_pair=set(); held_answers=set(); held_groups=set(); splits={}
    def group(r):
        g=r.get('scenario_id'); return (r.get('source','starter'),str(g)) if g not in (None,'') else None
    def keep(r,train=False):
        k=key(r); a=target(r); pair=(k,a)
        if not k or not a or k in seen_q or pair in seen_pair: return False
        if (group(r) is not None and group(r) in held_groups) or a in held_answers: return False
        seen_q.add(k); seen_pair.add(pair); return True
    for s in ('test','validation'):
        rows=v2[s]+seed[s]; rng.shuffle(rows); selected=[]
        for r in rows:
            if keep(r): selected.append(r)
            if len(selected)==500: break
        splits[s]=selected
        # Exclude overlap with ALL source held-out examples, not just exported subset.
        for r in rows:
            held_answers.add(target(r)); seen_q.add(key(r)); g=group(r)
            if g: held_groups.add(g)
    train=[]
    def take(pool,n):
        rng.shuffle(pool); count=0
        for r in pool:
            if count>=n: break
            if keep(r,True): train.append(r); count+=1
        return count
    nseed=take(seed['train'],149); nrail=take(rail,351); nqa=take(qa,2000)
    if nqa<1000: raise SystemExit(f'Only {nqa} eligible general-language rows; review filters or dataset version.')
    nv2=take(v2['train'],6000-len(train))
    if len(train)!=6000: raise SystemExit(f'Only {len(train)} distinct train rows accepted. No artificial padding.')
    if min(len(splits['validation']),len(splits['test']))<500: raise SystemExit('Insufficient distinct held-out examples for 500 validation + 500 test. Review leakage and source coverage; no padding.')
    rng.shuffle(train); splits['train']=train
    o.mkdir(parents=True,exist_ok=True)
    for s,rs in splits.items():
        write(o/f'{s}.jsonl',[{'messages':r['messages']} for r in rs]); write(o/f'{s}_provenance.jsonl',rs)
    # Human review sample, deliberately not reported as reviewed.
    with (o/'human_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['split','row_number','origin','conversation','dialect_ok','factual_ok','relevance_ok','notes'])
        for s,rs in splits.items():
            for i in rng.sample(range(len(rs)),min(100,len(rs))):
                r=rs[i]; w.writerow([s,i+1,r.get('origin','unknown'),json.dumps(r['messages'],ensure_ascii=False),'','','',''])
    report={'counts':{s:len(rs) for s,rs in splits.items()},'train_by_origin':dict(collections.Counter(r.get('origin','unknown') for r in train)), 'train_selection':{'v2':nv2,'qa':nqa,'rail':nrail,'starter':nseed},'v2_file_sha256':{s:hashlib.sha256(f.read_bytes()).hexdigest() for s,f in paths.items()},'upstream_sources':[QA,RAIL],'manual_review_performed_here':False,'seed':args.seed,'limitations':['V2 and starter synthetic; upstream QA synthetic with reported human review.','Railway historical; not airport ground truth.','Exact normalized user overlap and exact held-out response overlap filtered; semantic/template paraphrase leakage not ruled out.','No guarantee of dialect, factual accuracy, token length or model performance; native review necessary.','Validation/test are development splits, not independent human benchmark.','Upstream source revisions are not pinned; archive versions for reproducibility.']}
    (o/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
