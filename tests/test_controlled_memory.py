"""Information and budget invariants for the matched content experiment."""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from controlled_memory import ControlledReader
from controlled_memory import TextOnlyBank
from planned_memory import PlannedReader
from run_controlled import validate_resume


class Tokenizer:
    eos_token_id=0

    def __call__(self,text,add_special_tokens=False):
        return {"input_ids":[ord(c)+1 for c in text]}

    def decode(self,ids):
        return "".join(chr(int(value)-1) for value in ids if value)


class Bank:
    def __init__(self):self.active=[]
    def activate(self,ids):self.active=list(ids)
    def deactivate(self):self.active=[]


class Model:
    device="cpu"

    def __init__(self,bank,tok):
        self.bank,self.tok=bank,tok
        self.script="Steps: Bob\nAnswer: Paris\n"
        self.position=0
        self.observed=[]

    def __call__(self,*args,**kwargs):return self.forward(*args,**kwargs)

    def forward(self,input_ids):
        self.observed.append((list(self.bank.active),self.tok.decode(input_ids[0])))
        token=ord(self.script[self.position])+1 if self.position<len(self.script) else 0
        self.position+=1
        logits=torch.full((1,input_ids.shape[1],256),-100.0)
        logits[0,-1,token]=0.0
        return types.SimpleNamespace(logits=logits)


class Addresser:
    cell={"c1":{"s":"alice","rel":"friend","text":"Alice knows Bob."},
          "c2":{"s":"bob","rel":"city","text":"Bob lives in Paris."}}
    lk=types.SimpleNamespace(link_step=lambda step:"bob" if step=="Bob" else None)

    def __init__(self):self.events=[];self.seconds=0.0

    def candidates(self,question,hop=1,step=None,used=()):
        cid="c1" if hop==1 else "c2"
        self.events.append(dict(hop=hop,candidates=[cid]))
        return [cid],{"linked":True,"bm_top":99.0}


class ControlledMemoryTests(unittest.TestCase):
    def make_reader(self,content):
        tok=Tokenizer();bank=Bank();model=Model(bank,tok)
        lm=types.SimpleNamespace(tok=tok,model=model)
        reader=ControlledReader(lm,bank,Addresser(),{},content=content,verify=True,
                                rescue=False,cascade=True,max_rounds=4,max_new=48)
        return reader,model,bank

    def test_matched_routes_and_content_isolation(self):
        for content in ["lora","text","both"]:
            with self.subTest(content=content):
                reader,model,bank=self.make_reader(content)
                result=reader.answer({"question":"Where does Alice's friend live?"})
                self.assertEqual(result["pred"],"Paris")
                self.assertEqual(result["retrieved"],["c1","c2"])
                self.assertEqual(result["cell_activations"],2)
                self.assertEqual(bank.active,[])
                self.assertEqual(result["forward_calls"],len(model.observed))
                first=model.observed[0]
                second=model.observed[len("Steps: Bob\n")]
                if content=="lora":
                    self.assertNotIn("Context:",first[1])
                    self.assertEqual(first[0],["c1"])
                else:
                    self.assertIn("Alice knows Bob.",first[1])
                    self.assertIn("Bob lives in Paris.",second[1])
                    self.assertNotIn("Alice knows Bob.",second[1])
                    self.assertEqual(first[0],[] if content=="text" else ["c1"])

    def test_labels_cannot_enter_normal_inference(self):
        reader,model,bank=self.make_reader("lora")
        with self.assertRaises(ValueError):
            reader.answer({"question":"Q","gold":["c2"],"answer":"Paris"})
        self.assertEqual(model.observed,[])

    def test_resume_rejects_another_model_or_dataset(self):
        old=dict(model_sha256="m1",data_sha256="d1",bank_sha256="b1",n_queries=600)
        for field in ["model_sha256","data_sha256","n_queries"]:
            changed=dict(old);changed[field]="different"
            with self.assertRaises(ValueError):validate_resume(old,changed,[Path("raw_text_multi.jsonl")])

    def test_only_text_results_can_survive_attaching_a_bank(self):
        old=dict(model_sha256="m1",data_sha256="d1",bank_sha256=None,n_queries=600)
        new=dict(old,bank_sha256="b2")
        validate_resume(old,new,[Path("raw_text_multi.jsonl")])
        with self.assertRaises(ValueError):validate_resume(old,new,[Path("raw_lora_multi.jsonl")])

    def test_structured_control_reads_selected_records_without_lm_or_query_labels(self):
        class Address(Addresser):
            cell={"c1":{"s":"alice","rel":"person.manager","text":"Alice reports to Bob.","answer":"Bob"},
                  "c2":{"s":"bob","rel":"person.city","text":"Bob lives in Paris.","answer":"Paris"}}
            lk=types.SimpleNamespace(mask=lambda q:q,link_step=lambda step:"bob" if step=="Bob" else None)

            def candidates(self,question,hop=1,step=None,used=()):
                cid="c1" if hop==1 else "c2"
                return [cid],dict(linked=True,how="exact",top_rel_exists=True,entity=self.cell[cid]["s"])

        def unexpected(*args,**kwargs):raise AssertionError("KV fact reads must not invoke the LM")
        lm=types.SimpleNamespace(model=types.SimpleNamespace(forward=unexpected),generate=unexpected)
        planner=types.SimpleNamespace(predict=lambda q:(2,False,1.0))
        world={"entities":{"alice":{"type":"person","name":"Alice"},"bob":{"type":"person","name":"Bob"}}}
        reader=PlannedReader(lm,TextOnlyBank(),Address(),world,planner,"kv")
        result=reader.answer({"question":"Where does Alice's manager live?"})
        self.assertEqual(result["pred"],"Paris")
        self.assertEqual(result["retrieved"],["c1","c2"])
        self.assertEqual(result["forward_calls"],0)
        with self.assertRaises(ValueError):reader.answer({"question":"Q","answer":"gold answer"})


if __name__=="__main__":unittest.main()
