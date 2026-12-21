"""Train external read policies on separate worlds; freeze all memory artifacts."""
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from policy_data import build_training
from read_policy import ACTIONS,BOS,TYPES,ActionNetwork,action_mask,greedy_programs,input_batch,vocabulary
from templates import REL
from run_controlled import digest,dump

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'runs/read_policy'
FROZEN=['ckpt_final/model.safetensors','results_v2/lora_bank.pt',
        'runs/reading_probe/best_model/model.safetensors','runs/controlled_seed17/lora_bank.pt']


def validate(network,vocab,rows):
    predicted=greedy_programs(network,vocab,rows)
    groups=defaultdict(list)
    for row,program in zip(rows,predicted):
        ok=program==row['program']
        groups[row['source']+'/'+row['group']].append(ok)
    scores={key:dict(n=len(v),correct=sum(v),acc=sum(v)/len(v)) for key,v in groups.items()}
    return dict(macro=sum(v['acc'] for v in scores.values())/len(scores),groups=scores,
                correct=sum(p==r['program'] for r,p in zip(rows,predicted)),n=len(rows))


def batch_loss(network,vocab,rows):
    ids,lengths=input_batch([row['question'] for row in rows],vocab)
    memory,hidden,mask=network.encode(ids,lengths)
    kinds=[row['initial_type'] for row in rows]
    previous=torch.full((len(rows),),BOS);loss=0;count=0
    for index in range(max(len(row['program']) for row in rows)):
        labels=torch.tensor([ACTIONS.index(row['program'][index]) if index<len(row['program']) else -100 for row in rows])
        logits,hidden=network.step(memory,hidden,mask,previous,torch.tensor([TYPES.index(t) for t in kinds]))
        logits=logits.masked_fill(~action_mask(kinds,[index]*len(rows)),-1e9)
        loss=loss+F.cross_entropy(logits,labels,ignore_index=-100,reduction='sum')
        count+=int(labels.ne(-100).sum())
        for i,row in enumerate(rows):
            if index<len(row['program']) and row['program'][index] in REL:
                kinds[i]=REL[row['program'][index]]['obj'] or 'literal'
        previous=labels.clamp(min=0)
    return loss/count


def train(name,rows,dev,vocab):
    directory=OUTPUT/name;directory.mkdir(parents=True,exist_ok=True)
    rng=random.Random(42);torch.manual_seed(42)
    architecture=dict(embedding=64,hidden=64)
    network=ActionNetwork(len(vocab)+2,**architecture)
    optimizer=torch.optim.AdamW(network.parameters(),lr=0.001)
    strata=defaultdict(list)
    for r in rows:strata[r['group']].append(r)
    keys=sorted(strata);history=[];best=-1;training_seconds=0.0
    for step in range(1,1501):
        batch=[rng.choice(strata[rng.choice(keys)]) for _ in range(96)]
        network.train();start=time.perf_counter()
        loss=batch_loss(network,vocab,batch)
        loss.backward();torch.nn.utils.clip_grad_norm_(network.parameters(),1.0)
        optimizer.step();optimizer.zero_grad()
        training_seconds+=time.perf_counter()-start
        if step%100==0:print('POLICY_TRAIN',name,step,'loss',round(float(loss.detach()),4),'seconds',round(training_seconds,1),flush=True)
        if step in {100,300,700,1500}:
            score=validate(network,vocab,dev)
            history.append(dict(step=step,training_seconds=training_seconds,**score))
            print('POLICY_DEV',name,step,json.dumps(score),flush=True)
            if score['macro']>best:
                best=score['macro']
                torch.save(dict(state=network.state_dict(),vocab=vocab,architecture=architecture,
                                step=step,dev_macro=best),directory/'policy.pt')
            dump(directory/'learning_curve.json',dict(history=history,parameters=sum(p.numel() for p in network.parameters()),
                 examples=len(rows),training_seconds=training_seconds,selected_dev_macro=best))


def main():
    torch.set_num_threads(2);OUTPUT.mkdir(parents=True,exist_ok=True)
    before={path:digest(ROOT/path) for path in FROZEN}
    dump(OUTPUT/'frozen_before.json',before)
    start=time.perf_counter()
    seen,augmented,dev,metadata=build_training();vocab=vocabulary(augmented)
    metadata.update(steps=1500,batch_size=96,seed=42,lr=0.001,threads=2,
                    vocab_words=len(vocab),sampling='uniform program groups; then uniform examples',
                    data_setup_seconds=time.perf_counter()-start)
    dump(OUTPUT/'protocol.json',metadata)
    for name,rows in [('seen',seen),('augmented',augmented)]:
        with (OUTPUT/f'{name}_examples.jsonl').open('w',encoding='utf-8') as stream:
            for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (OUTPUT/'dev_examples.jsonl').open('w',encoding='utf-8') as stream:
        for row in dev:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    print('POLICY_PROTOCOL',json.dumps(metadata),flush=True)
    train('seen',seen,dev,vocab);train('augmented',augmented,dev,vocab)
    after={path:digest(ROOT/path) for path in FROZEN}
    if before!=after:raise RuntimeError('Frozen LM or bank changed')
    dump(OUTPUT/'frozen_after_training.json',after)
    print('POLICY_TRAIN_COMPLETE',flush=True)


if __name__=='__main__':main()
