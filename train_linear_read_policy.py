"""Exploratory dev-selected policy; training examples are identical to the GRU's."""
import time
from collections import defaultdict
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

from linear_read_policy import LinearReadPolicy
from run_controlled import dump,load_lines

ROOT=Path(__file__).resolve().parent


def main():
    output=ROOT/'runs/read_policy/linear';output.mkdir(exist_ok=True)
    rows=load_lines(ROOT/'runs/read_policy/augmented_examples.jsonl')
    dev=load_lines(ROOT/'runs/read_policy/dev_examples.jsonl')
    trials=[];best=-1
    with threadpool_limits(limits=2):
        for C in [1,10]:
            start=time.perf_counter();policy=LinearReadPolicy(C).fit(rows);seconds=time.perf_counter()-start
            groups=defaultdict(list)
            for r in dev:
                program,_=policy.program(r['question'],r['initial_type'])
                groups[r['source']+'/'+r['group']].append(program==r['program'])
            scores={k:dict(n=len(v),correct=sum(v),acc=sum(v)/len(v)) for k,v in groups.items()}
            macro=sum(r['acc'] for r in scores.values())/len(scores)
            trial=dict(C=C,macro=macro,seconds=seconds,groups=scores,models=len(policy.models))
            trials.append(trial);print('LINEAR_DEV',trial,flush=True)
            if macro>best:best=macro;joblib.dump(policy,output/'policy.joblib')
    dump(output/'selection.json',dict(primary='linear',dev_macro=best,trials=trials,
        caveat='Exploratory after initial GRU test; no held test labels used for fit/selection. Fresh world 59 is additional confirmation.'))
    print('LINEAR_TRAIN_COMPLETE',flush=True)


if __name__=='__main__':main()
