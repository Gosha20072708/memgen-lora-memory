"""Dev-select stop/continue policy without replacing the existing addresser."""
import time
from collections import defaultdict
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

from linear_read_policy import ControlReadPolicy
from run_controlled import dump,load_lines
from templates import REL

ROOT=Path(__file__).resolve().parent


def main():
    output=ROOT/'runs/read_policy/control';output.mkdir(exist_ok=True)
    rows=load_lines(ROOT/'runs/read_policy/augmented_examples.jsonl')
    dev=load_lines(ROOT/'runs/read_policy/dev_examples.jsonl');trials=[];best=-1
    with threadpool_limits(limits=2):
        for C,weight in [(1,None),(10,None),(1,'balanced'),(10,'balanced')]:
            start=time.perf_counter();policy=ControlReadPolicy(C,class_weight=weight).fit(rows);seconds=time.perf_counter()-start
            groups=defaultdict(list)
            for r in dev:
                history=[];kind=r['initial_type'];correct=True
                for action in r['program']:
                    predicted,_=policy.decide(r['question'],history,kind)
                    correct=correct and predicted==('READ' if action in REL else action)
                    if action in REL:history.append(action);kind=REL[action]['obj'] or 'literal'
                groups[r['source']+'/'+r['group']].append(correct)
            scores={k:dict(n=len(v),correct=sum(v),acc=sum(v)/len(v)) for k,v in groups.items()}
            macro=sum(r['acc'] for r in scores.values())/len(scores)
            trial=dict(C=C,class_weight=weight,macro=macro,seconds=seconds,groups=scores,models=len(policy.models));trials.append(trial)
            print('CONTROL_DEV',trial,flush=True)
            if macro>best:best=macro;joblib.dump(policy,output/'policy.joblib')
    dump(output/'selection.json',dict(primary='control',dev_macro=best,trials=trials,
        criterion='macro exact READ/ANSWER/BRIDGE decisions on correct dev histories; existing addresser unchanged',
        caveat='Exploratory after initial tests. Fresh KV world 67 not used before selection.'))


if __name__=='__main__':main()
