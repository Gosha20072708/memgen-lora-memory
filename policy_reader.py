"""Execute learned read/stop actions against an immutable LoRA or KV backend."""
import time

from generator import cap,ref
from lm_format import format_prompt,parse_answer
from templates import REL


class PolicyReader:
    def __init__(self,lm,bank,address,world,policy,content='lora'):
        if content not in {'lora','kv'}:raise ValueError(content)
        self.lm,self.bank,self.ad,self.world,self.policy,self.content=lm,bank,address,world,policy,content
        self.by_key={(c['s'],c['rel']):cid for cid,c in address.cell.items()}
        if len(self.by_key)!=len(address.cell):raise ValueError('Functional schema requires unique subject/relation keys')

    def answer(self,q):
        if set(q)!={'question'}:raise ValueError('Inference accepts only question')
        start=time.perf_counter();cpu=time.process_time()
        self.policy.cache=None
        question=q['question'];masked=self.ad.lk.mask(question)
        used=[];values=[];history=[];attempts=[];trace=[];decisions=[]
        counts=dict(forward_calls=0,input_positions=0,generated_tokens_all_attempts=0,
                    cell_activations=0,segment_input_positions=0)
        policy_seconds=0.0;address_seconds=0.0
        forward=self.lm.model.forward
        def counted(*args,**kwargs):
            ids=kwargs.get('input_ids',args[0] if args else None)
            counts['forward_calls']+=1
            if ids is not None:counts['input_positions']+=ids.numel()
            return forward(*args,**kwargs)
        self.lm.model.forward=counted
        def result(pred):
            return dict(pred=pred,raw='Steps: '+' > '.join(values)+'\nAnswer: '+pred,
                retrieved=used,attempts=attempts,trace=trace,decisions=decisions,
                seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                policy_seconds=policy_seconds,address_seconds=address_seconds,**counts)
        try:
            tick=time.perf_counter();entity,how=self.ad.lk.link(question)
            address_seconds+=time.perf_counter()-tick
            if entity is None or how=='fuzzy':
                trace.append('reject:unbound_identity');return result('unknown')
            for _ in range(5):
                current_type=self.world['entities'][entity]['type'] if entity is not None else 'literal'
                tick=time.perf_counter()
                action,p=self.policy.decide(masked,history,current_type)
                policy_seconds+=time.perf_counter()-tick
                decisions.append(dict(action=action,p=p,current_type=current_type,history=list(history)))
                if action=='READ':
                    if len(used)>=4 or entity is None:
                        trace.append('reject:invalid_transition');return result('unknown')
                    tick=time.perf_counter()
                    candidates,info=self.ad.candidates(question,len(history)+1,values[-1] if values else None,used)
                    address_seconds+=time.perf_counter()-tick
                    if not info.get('top_rel_exists',True):
                        trace.append('reject:missing_relation');return result('unknown')
                    candidates=[cid for cid in candidates if self.ad.cell[cid]['s']==entity]
                    if not candidates:return result('unknown')
                    action=self.ad.cell[candidates[0]]['rel']
                    decisions[-1].update(policy_action='READ',action=action,address_source='frozen_current')
                if action not in REL:
                    if not values:return result('unknown')
                    if action=='ANSWER':return result(values[-1])
                    if action!='BRIDGE':raise ValueError('Unknown policy action')
                    self.bank.deactivate()
                    raw,pt,gt=self.lm.generate(format_prompt(question)+'Steps: '+' > '.join(values)+'\n')
                    counts['segment_input_positions']+=pt;counts['generated_tokens_all_attempts']+=gt
                    attempts.append(dict(cell=None,raw=raw))
                    return result(parse_answer(raw))
                if len(used)>=4 or entity is None or REL[action]['subj']!=current_type:
                    trace.append('reject:invalid_transition');return result('unknown')
                cid=self.by_key.get((entity,action))
                if cid is None:
                    trace.append('reject:missing_relation');return result('unknown')
                if cid in used:
                    trace.append('reject:repeated_cell');return result('unknown')
                c=self.ad.cell[cid]
                x=ref(self.world,c['s']) if c['s']!='USER' else ''
                canonical=cap(REL[action]['q_seen'][0].format(x=x))
                if self.content=='kv':
                    self.bank.deactivate();value=c['answer'];raw='Stored value: '+value;pt=gt=0
                else:
                    self.bank.activate([cid])
                    raw,pt,gt=self.lm.generate(format_prompt(canonical));value=parse_answer(raw)
                self.bank.deactivate()
                counts['cell_activations']+=1;counts['segment_input_positions']+=pt
                counts['generated_tokens_all_attempts']+=gt
                attempts.append(dict(cell=cid,question=canonical,raw=raw))
                if not value or value.strip().lower()=='unknown':return result('unknown')
                used.append(cid);values.append(value);history.append(action)
                tick=time.perf_counter();entity=self.ad.lk.link_step(value)
                address_seconds+=time.perf_counter()-tick
            trace.append('reject:limit');return result('unknown')
        finally:
            self.bank.deactivate();self.lm.model.forward=forward
