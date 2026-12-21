"""Audit archived read-policy rows, held-surface exclusion and frozen artifacts."""
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lm_format import is_correct

OUT=ROOT/'experiments/read_policy';ARCHIVE=OUT/'results'


def content(path):return gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes()
def rows(path):return [json.loads(line) for line in content(path).decode('utf-8').splitlines()]
def read(path):return json.loads(content(path).decode('utf-8'))


def mask(question,world):
    types={'person':'PERSONENT','team':'TEAMENT','client':'CLIENTENT','service':'SERVICEENT'}
    entities=[e for e in world['entities'].values() if e['type']!='user'];found=[]
    for e in sorted(entities,key=lambda e:-len(e['name'])):
        pattern=r'(?<![\w-])'+re.escape(e['name'].lower())+r'(?![\w-])'
        for match in re.finditer(pattern,question.lower()):
            if not any(match.start()<end and start<match.end() for start,end,_ in found):
                found.append((match.start(),match.end(),types[e['type']]))
    result='';previous=0
    for start,end,token in sorted(found):result+=question[previous:start]+token;previous=end
    return result+question[previous:]


def main():
    checked=[];local_matches=0;carrier_matches={};held=set()
    for seed,expected in [(7,8),(17,8),(53,3),(59,2),(67,2)]:
        data=(ROOT/'data' if seed==7 else (ROOT/'experiments/controlled_memory/results/datasets/seed17' if seed==17 else ARCHIVE/f'test{seed}'))
        path=data/('queries.jsonl' if seed==7 else 'queries.jsonl.gz')
        questions=rows(path);world=read(data/'world.json');by_id={q['id']:q for q in questions}
        held.update(mask(q['question'],world).lower() for q in questions if q.get('tpl_split')=='held')
        folder=ARCHIVE/f'eval{seed}';paths=list(folder.glob('raw_*.jsonl.gz'))
        assert len(paths)==expected,(seed,len(paths))
        stored={}
        for file in paths:
            values=rows(file);name=file.name[4:-9];stored[name]=values
            assert [r['id'] for r in values]==[q['id'] for q in questions],str(file)
            for r in values:
                q=by_id[r['id']]
                assert r['gold']==q['gold'] and r['answer']==q['answer'],(seed,name,r['id'])
                assert r['ok']==is_correct(r['pred'],q['aliases']),(seed,name,r['id'])
            raw=ROOT/f'runs/read_policy/eval{seed}'/file.name[:-3]
            if raw.exists():assert raw.read_bytes()==content(file);local_matches+=1
            checked.append(dict(seed=seed,method=name,n=len(values),correct=sum(r['ok'] for r in values)))
        if seed in [7,17]:
            for variant in ['seen','augmented','linear','control']:
                a=stored[variant+'_lora'];b=stored[variant+'_kv']
                carrier_matches[f'{seed}/{variant}']=sum(x['pred']==y['pred'] for x,y in zip(a,b))
    train=rows(ARCHIVE/'root/augmented_examples.jsonl.gz')
    train_surfaces={r['question'].lower() for r in train}
    overlap=train_surfaces&held
    assert not overlap,sorted(overlap)
    dev=rows(ARCHIVE/'root/dev_examples.jsonl.gz')
    assert not any(r['source']=='extra' and r['question'].lower() in train_surfaces for r in dev)
    before=read(ARCHIVE/'root/frozen_before.json')
    assert before==read(ARCHIVE/'root/frozen_after_training.json')==read(ARCHIVE/'root/frozen_after_evaluation.json')
    previous={r['path']:r['sha256'] for r in read(ROOT/'experiments/controlled_memory/weights_manifest.json')['files']}
    assert all(previous[path]==sha for path,sha in before.items())
    verified=0
    for path,sha in before.items():
        file=ROOT/path
        if file.exists():assert hashlib.sha256(file.read_bytes()).hexdigest()==sha;verified+=1
    output=dict(conditions=len(checked),rows=sum(r['n'] for r in checked),labels_and_exact_match='passed',
        local_raw_files_matched=local_matches,held_train_exact_surface_overlap=len(overlap),
        frozen_artifacts_unchanged=True,local_frozen_files_verified=verified,
        carrier_identical_predictions=carrier_matches,checked=checked)
    (OUT/'AUDIT.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(output['conditions'],'conditions;',output['rows'],'rows verified; frozen artifacts unchanged')


if __name__=='__main__':main()
