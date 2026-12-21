"""Compare trained policies with frozen canonical controllers on the same banks."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import joblib
from transformers import AutoModelForCausalLM,AutoTokenizer

import generator
from address import EntityLinker,HybridAddresser
from calibrate import train_classifier
from controlled_memory import TextOnlyBank,RankedAddresser
from evaluate import LM,group_key,Retriever
from lm_format import is_correct
from lora_memory import LoRABank
from policy_reader import PolicyReader
from read_policy import ReadPolicy
from planned_memory import PlannedReader,train_planner
from run_controlled import digest,dump,load_lines,summarize

ROOT=Path(__file__).resolve().parent
CASES={7:('data','ckpt_final','results_v2/lora_bank.pt'),
       17:('runs/controlled_seed17/data','runs/reading_probe/best_model','runs/controlled_seed17/lora_bank.pt'),
       53:('runs/read_policy/test53','ckpt_final',None),
       59:('runs/read_policy/test59','ckpt_final',None),
       67:('runs/read_policy/test67','ckpt_final',None)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',default='7,17,53')
    parser.add_argument('--variants',default='seen,augmented')
    args=parser.parse_args();torch.set_num_threads(2)
    before=json.loads((ROOT/'runs/read_policy/frozen_before.json').read_text())
    if any(digest(ROOT/path)!=sha for path,sha in before.items()):raise RuntimeError('Frozen artifact mismatch before evaluation')
    variants=args.variants.split(',')
    if not any(name in variants for name in ['linear','control']):
        scores={name:torch.load(ROOT/f'runs/read_policy/{name}/policy.pt',weights_only=True)['dev_macro'] for name in ['seen','augmented']}
        dump(ROOT/'runs/read_policy/selection.json',dict(primary=max(scores,key=scores.get),dev_scores=scores,
             criterion='highest dev macro exact program; selected before first test rollout'))
    for seed in map(int,args.seeds.split(',')):
        datap,modelp,bankp=CASES[seed];data=ROOT/datap
        if seed in [53,59,67] and not data.exists():generator.generate(seed=seed,out=str(data))
        world=json.loads((data/'world.json').read_text());cells=load_lines(data/'cells.jsonl');questions=load_lines(data/'queries.jsonl')
        output=ROOT/f'runs/read_policy/eval{seed}';output.mkdir(parents=True,exist_ok=True)
        tok=AutoTokenizer.from_pretrained(str(ROOT/modelp),local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained(str(ROOT/modelp),local_files_only=True).eval();lm=LM(model,tok)
        if bankp:
            if seed==17:
                binding=json.loads((ROOT/bankp).with_suffix('.manifest.json').read_text())
                if not binding['complete'] or binding['model_sha256']!=digest(ROOT/modelp/'model.safetensors') or binding['cells_sha256']!=digest(data/'cells.jsonl'):
                    raise ValueError('Bank binding mismatch')
            bank=LoRABank(model,tok,rank=4);bank.load(str(ROOT/bankp))
        else:bank=TextOnlyBank()
        address=SimpleNamespace(cell={c['id']:c for c in cells},lk=EntityLinker(world))
        summary={}
        if seed in [53,59,67]:
            classifier=train_classifier(test_seed=seed,test_cells=cells,test_linker=address.lk)
            calib=json.loads((ROOT/'calib.json').read_text())
            base=HybridAddresser(world,cells,classifier,Retriever(cells,'bm25multi'),gate=calib['gate'])
            reader=PlannedReader(lm,bank,RankedAddresser(base),world,train_planner(),'kv')
            rows=[]
            with (output/'raw_current_kv.jsonl').open('w',encoding='utf-8') as stream:
                for q in questions:
                    result=reader.answer({'question':q['question']})
                    row=dict(id=q['id'],type=q['type'],subtype=q['subtype'],group=group_key(q),
                        tpl_split=q.get('tpl_split'),gold=q['gold'],answer=q['answer'],
                        ok=is_correct(result['pred'],q['aliases']),**result)
                    rows.append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            summary['current_kv']=summarize(rows)
        for variant in variants:
            policy_path=ROOT/f'runs/read_policy/{variant}/policy.{"joblib" if variant in ["linear","control"] else "pt"}'
            policy=joblib.load(policy_path) if variant in ['linear','control'] else ReadPolicy.load(policy_path)
            policy_address=address
            if variant=='control':
                if seed in [7,17]:
                    cache=ROOT/('runs/controlled_memory/classifier.joblib' if seed==7 else 'runs/transfer_seed17/classifier.joblib')
                    saved=joblib.load(cache)
                    if saved['key']!=digest(data/'cells.jsonl'):raise ValueError('Address cache mismatch')
                    calib=json.loads((ROOT/'calib.json').read_text())
                    base=HybridAddresser(world,cells,saved['classifier'],Retriever(cells,'bm25multi'),gate=calib['gate'])
                policy_address=RankedAddresser(base)
            for content in (['lora','kv'] if bankp else ['kv']):
                name=f'{variant}_{content}';rows=[]
                reader=PolicyReader(lm,bank,policy_address,world,policy,content)
                with (output/f'raw_{name}.jsonl').open('w',encoding='utf-8') as stream:
                    for index,q in enumerate(questions):
                        result=reader.answer({'question':q['question']})
                        row=dict(id=q['id'],type=q['type'],subtype=q['subtype'],group=group_key(q),
                            tpl_split=q.get('tpl_split'),gold=q['gold'],answer=q['answer'],
                            ok=is_correct(result['pred'],q['aliases']),**result)
                        rows.append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                        if (index+1)%100==0:print('POLICY_EVAL',seed,name,index+1,sum(r['ok'] for r in rows),flush=True)
                summary[name]=summarize(rows);dump(output/'summary.json',summary)
        dump(output/'metadata.json',dict(seed=seed,model_sha256=digest(ROOT/modelp/'model.safetensors'),
             bank_sha256=digest(ROOT/bankp) if bankp else None,data_sha256=digest(data/'queries.jsonl'),
             policies={name:digest(ROOT/f'runs/read_policy/{name}/policy.{"joblib" if name in ["linear","control"] else "pt"}') for name in variants}))
        print('POLICY_WORLD_COMPLETE',seed,json.dumps({k:v['ALL']['acc'] for k,v in summary.items()}),flush=True)
    after={path:digest(ROOT/path) for path in before}
    if before!=after:raise RuntimeError('Frozen artifact changed during evaluation')
    dump(ROOT/'runs/read_policy/frozen_after_evaluation.json',after)


if __name__=='__main__':main()
