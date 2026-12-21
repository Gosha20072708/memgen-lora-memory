"""A small external, autoregressive read-action policy. No LM/bank training."""
import math
import re

import torch
from torch import nn

from templates import REL

ACTIONS=list(REL)+["ANSWER","BRIDGE"]
TYPES=["person","team","service","client","user","literal"]
BOS=len(ACTIONS)


def tokenize(text):
    return re.findall(r"[a-z]+|\d+|[^\w\s]",text.lower())


def vocabulary(rows):
    return {word:i+2 for i,word in enumerate(sorted({w for row in rows for w in tokenize(row['question'])}))}


def encode(text,vocab):return [vocab.get(w,1) for w in tokenize(text)] or [1]


def input_batch(texts,vocab):
    sequences=[encode(text,vocab) for text in texts]
    lengths=torch.tensor([len(row) for row in sequences])
    ids=torch.zeros(len(texts),int(lengths.max()),dtype=torch.long)
    for i,row in enumerate(sequences):ids[i,:len(row)]=torch.tensor(row)
    return ids,lengths


def action_mask(types,read_counts):
    mask=torch.zeros(len(types),len(ACTIONS),dtype=torch.bool)
    for i,(kind,count) in enumerate(zip(types,read_counts)):
        if count<4:
            for j,relation in enumerate(REL):mask[i,j]=REL[relation]['subj']==kind
        if count:mask[i,-2:]=True
    return mask


class ActionNetwork(nn.Module):
    def __init__(self,nwords,embedding=64,hidden=64):
        super().__init__()
        size=hidden*2
        self.word=nn.Embedding(nwords,embedding,padding_idx=0)
        self.encoder=nn.GRU(embedding,hidden,batch_first=True,bidirectional=True)
        self.action=nn.Embedding(len(ACTIONS)+1,32)
        self.kind=nn.Embedding(len(TYPES),16)
        self.decoder=nn.GRUCell(32+16+size,size)
        self.output=nn.Linear(2*size,len(ACTIONS))

    def encode(self,ids,lengths):
        packed=nn.utils.rnn.pack_padded_sequence(self.word(ids),lengths.cpu(),batch_first=True,enforce_sorted=False)
        encoded,hidden=self.encoder(packed)
        encoded,_=nn.utils.rnn.pad_packed_sequence(encoded,batch_first=True)
        return encoded,torch.cat([hidden[-2],hidden[-1]],dim=1),ids[:,:encoded.shape[1]].ne(0)

    def step(self,memory,hidden,mask,previous,kinds):
        scores=(memory*hidden[:,None,:]).sum(-1)/math.sqrt(hidden.shape[-1])
        weights=scores.masked_fill(~mask,-1e9).softmax(-1)
        context=(weights[:,:,None]*memory).sum(1)
        hidden=self.decoder(torch.cat([self.action(previous),self.kind(kinds),context],dim=1),hidden)
        return self.output(torch.cat([hidden,context],dim=1)),hidden


class ReadPolicy:
    def __init__(self,network,vocab):
        self.network=network.eval();self.vocab=vocab;self.cache=None

    @torch.no_grad()
    def decide(self,question,history,current_type):
        # History contains relation names only, never cell values or test labels.
        if self.cache is None or self.cache[0]!=question:
            ids,lengths=input_batch([question],self.vocab)
            self.cache=(question,self.network.encode(ids,lengths))
        memory,initial,mask=self.cache[1]
        hidden=initial.clone();previous=torch.tensor([BOS])
        for relation in history:
            _,hidden=self.network.step(memory,hidden,mask,previous,torch.tensor([TYPES.index(REL[relation]['subj'])]))
            previous=torch.tensor([ACTIONS.index(relation)])
        logits,_=self.network.step(memory,hidden,mask,previous,torch.tensor([TYPES.index(current_type)]))
        legal=action_mask([current_type],[len(history)])
        p=logits.masked_fill(~legal,-1e9).softmax(-1)[0]
        action=int(p.argmax())
        return ACTIONS[action],float(p[action])

    def program(self,question,initial_type):
        history=[];kind=initial_type;probabilities=[]
        for _ in range(5):
            action,p=self.decide(question,history,kind);probabilities.append(p)
            if action not in REL:return history+[action],probabilities
            history.append(action);kind=REL[action]['obj'] or 'literal'
        return history+["LIMIT"],probabilities

    @classmethod
    def load(cls,path):
        payload=torch.load(path,weights_only=True)
        network=ActionNetwork(len(payload['vocab'])+2,**payload['architecture'])
        network.load_state_dict(payload['state'])
        return cls(network,payload['vocab'])


@torch.no_grad()
def greedy_programs(network,vocab,rows,batch_size=96):
    output=[];network.eval()
    for offset in range(0,len(rows),batch_size):
        batch=rows[offset:offset+batch_size]
        ids,lengths=input_batch([r['question'] for r in batch],vocab)
        memory,hidden,mask=network.encode(ids,lengths)
        kinds=[r['initial_type'] for r in batch];alive=[True]*len(batch)
        programs=[[] for _ in batch];previous=torch.full((len(batch),),BOS)
        for step in range(5):
            logits,hidden=network.step(memory,hidden,mask,previous,torch.tensor([TYPES.index(t) for t in kinds]))
            predicted=logits.masked_fill(~action_mask(kinds,[step]*len(batch)),-1e9).argmax(-1)
            for i,index in enumerate(predicted.tolist()):
                if not alive[i]:continue
                action=ACTIONS[index];programs[i].append(action)
                if action in REL:kinds[i]=REL[action]['obj'] or 'literal'
                else:alive[i]=False
            previous=predicted
        output.extend(programs)
    return output
