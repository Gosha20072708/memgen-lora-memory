"""Policy state, typed decoding, and immutable-carrier inference invariants."""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from address import EntityLinker
from controlled_memory import TextOnlyBank
from policy_reader import PolicyReader
from read_policy import ActionNetwork,ReadPolicy,greedy_programs,vocabulary


class PolicyTests(unittest.TestCase):
    def test_batch_and_online_decoding_agree(self):
        torch.manual_seed(7);torch.set_num_threads(2)
        rows=[dict(question='find personent team',initial_type='person'),
              dict(question='retrieve serviceent owner',initial_type='service'),
              dict(question='what is my home city',initial_type='user')]
        vocab=vocabulary(rows);network=ActionNetwork(len(vocab)+2).eval()
        batch=greedy_programs(network,vocab,rows)
        online=ReadPolicy(network,vocab)
        self.assertEqual(batch,[online.program(r['question'],r['initial_type'])[0] for r in rows])

    def reader(self):
        world={'entities':{'a':{'name':'Alice','type':'person'},'b':{'name':'Bob','type':'person'}}}
        cells={'c1':dict(s='a',rel='person.manager',answer='Bob',text='Alice reports to Bob.'),
               'c2':dict(s='b',rel='person.city',answer='Paris',text='Bob lives in Paris.')}
        observed=[]
        def decide(question,history,current_type):
            observed.append((question,list(history),current_type))
            return ['person.manager','person.city','ANSWER'][len(history)],1.0
        def unexpected(*args,**kwargs):raise AssertionError('KV facts must not invoke the LM')
        lm=types.SimpleNamespace(model=types.SimpleNamespace(forward=unexpected),generate=unexpected)
        address=types.SimpleNamespace(cell=cells,lk=EntityLinker(world))
        reader=PolicyReader(lm,TextOnlyBank(),address,world,types.SimpleNamespace(decide=decide),'kv')
        return reader,observed

    def test_policy_sees_relation_history_and_types_but_no_fact_values(self):
        reader,observed=self.reader()
        result=reader.answer({'question':"Where does Alice's manager live?"})
        self.assertEqual(result['pred'],'Paris')
        self.assertEqual(result['retrieved'],['c1','c2'])
        self.assertEqual([r[2] for r in observed],['person','person','literal'])
        self.assertEqual(observed[-1][1],['person.manager','person.city'])
        self.assertNotIn('Bob',str(observed));self.assertNotIn('Paris',str(observed))
        self.assertEqual(result['forward_calls'],0)
        with self.assertRaises(ValueError):reader.answer({'question':'Q','gold':['c1']})

    def test_missing_relation_abstains_instead_of_reading_neighbour(self):
        reader,_=self.reader();reader.by_key.pop(('a','person.manager'))
        result=reader.answer({'question':"Where does Alice's manager live?"})
        self.assertEqual(result['pred'],'unknown');self.assertEqual(result['retrieved'],[])
        self.assertEqual(result['trace'],['reject:missing_relation'])

    def test_control_policy_keeps_current_relation_addresser(self):
        reader,observed=self.reader();calls=[]
        def decide(question,history,current_type):
            observed.append((question,list(history),current_type))
            return ('READ' if len(history)<2 else 'ANSWER'),1.0
        def candidates(question,hop,step,used):
            calls.append((hop,step,list(used)))
            return (['c1'] if hop==1 else ['c2']),dict(top_rel_exists=True)
        reader.policy.decide=decide;reader.ad.candidates=candidates
        result=reader.answer({'question':"Where does Alice's manager live?"})
        self.assertEqual(result['pred'],'Paris')
        self.assertEqual(calls,[(1,None,[]),(2,'Bob',['c1'])])
        self.assertEqual(result['decisions'][0]['address_source'],'frozen_current')
        self.assertEqual(result['decisions'][0]['action'],'person.manager')
        self.assertNotIn('Bob',str(observed))


if __name__=='__main__':unittest.main()
