"""Interleaved timing of current and learned policies, after training stops."""
import json
import random
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import joblib
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from address import EntityLinker,HybridAddresser
from controlled_memory import RankedAddresser
from evaluate import LM,Retriever,group_key
from lm_format import is_correct
from lora_memory import LoRABank
from planned_memory import PlannedReader,train_planner
from policy_reader import PolicyReader
from read_policy import ReadPolicy
from run_controlled import dump,load_lines,summarize

ROOT=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2);output=ROOT/'runs/read_policy'
    world=json.loads((ROOT/'data/world.json').read_text());cells=load_lines(ROOT/'data/cells.jsonl')
    questions=load_lines(ROOT/'data/queries.jsonl');groups=defaultdict(list)
    for q in questions:groups[group_key(q)].append(q)
    rng=random.Random(9217)
    selected=[q for key in sorted(groups) for q in rng.sample(groups[key],4)]
    tok=AutoTokenizer.from_pretrained(str(ROOT/'ckpt_final'),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(ROOT/'ckpt_final'),local_files_only=True).eval();lm=LM(model,tok)
    bank=LoRABank(model,tok,rank=4);bank.load(str(ROOT/'results_v2/lora_bank.pt'))
    classifier=joblib.load(ROOT/'runs/controlled_memory/classifier.joblib')['classifier']
    calib=json.loads((ROOT/'calib.json').read_text())
    base=HybridAddresser(world,cells,classifier,Retriever(cells,'bm25multi'),gate=calib['gate'])
    planner=train_planner();address=SimpleNamespace(cell={c['id']:c for c in cells},lk=EntityLinker(world))
    readers={}
    for content in ['lora','kv']:
        readers['current_'+content]=PlannedReader(lm,bank,RankedAddresser(base),world,planner,content)
        for variant in ['seen','augmented']:
            readers[variant+'_'+content]=PolicyReader(lm,bank,address,world,
                ReadPolicy.load(ROOT/f'runs/read_policy/{variant}/policy.pt'),content)
        readers['linear_'+content]=PolicyReader(lm,bank,address,world,joblib.load(ROOT/'runs/read_policy/linear/policy.joblib'),content)
        readers['control_'+content]=PolicyReader(lm,bank,RankedAddresser(base),world,joblib.load(ROOT/'runs/read_policy/control/policy.joblib'),content)
    for reader in readers.values():reader.answer({'question':selected[0]['question']})
    results=defaultdict(list)
    with (output/'timing.jsonl').open('w',encoding='utf-8') as stream:
        for repeat in range(2):
            order=list(selected);rng.shuffle(order)
            for index,q in enumerate(order):
                methods=list(readers);rng.shuffle(methods)
                for name in methods:
                    result=readers[name].answer({'question':q['question']})
                    row=dict(method=name,repeat=repeat,id=q['id'],type=q['type'],group=group_key(q),
                        gold=q['gold'],tpl_split=q['tpl_split'],ok=is_correct(result['pred'],q['aliases']),**result)
                    results[name].append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                if (index+1)%12==0:print('POLICY_TIMING',repeat,index+1,flush=True)
    weighted={}
    for name,rows in results.items():
        s=summarize(rows)
        weighted[name]={field:sum(len(items)/len(questions)*s[key][field] for key,items in groups.items())
                        for field in ['seconds','cpu_seconds','forward_calls','input_positions','acc']}
    dump(output/'timing_summary.json',dict(queries=48,repeats=2,seed=9217,weighted_full_mix=weighted,
         methods={name:summarize(rows)['ALL'] for name,rows in results.items()}))
    print('POLICY_TIMING_COMPLETE',flush=True)


if __name__=='__main__':main()
