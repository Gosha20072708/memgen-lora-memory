"""Explicit extra supervision; none of the original held templates is a source."""
from collections import Counter

import generator
from address import EntityLinker
from templates import REL

TRAIN_FORMS={
 'person.team':["Identify the work team associated with {x}.","Give {x}'s team membership."],
 'person.role':["Return {x}'s job title.","Retrieve the employment position for {x}."],
 'person.city':["Give the home city associated with {x}.","Report the place where {x} resides."],
 'person.manager':["Identify the supervisor to whom {x} reports.","Fetch {x}'s direct manager."],
 'person.diet':["Report the foods {x} has to avoid.","Identify what {x} cannot eat."],
 'team.lead':["Identify the person in charge of {x}.","Fetch the individual running {x}."],
 'team.channel':["Return the Slack destination used by {x}.","Provide {x}'s work discussion channel."],
 'service.owner':["Identify the team responsible for {x}.","Fetch the maintaining team for {x}."],
 'service.runtime':["Report the language version powering {x}.","Retrieve {x}'s execution runtime."],
 'service.database':["Retrieve the DBMS behind {x}.","Report the storage engine that {x} uses."],
 'service.depends':["Fetch the service required by {x}.","Identify the dependency called by {x}."],
 'client.manager':["Fetch the colleague managing {x}'s account.","Identify the account handler for {x}."],
 'client.service':["Identify the product on which {x} relies most.","Fetch the principal service purchased by {x}."],
 'user.team':["Give my organizational team membership.","Identify the team I belong to at work."],
 'user.home_city':["Retrieve my city of residence.","Report the city where my home is located."],
 'user.parents_city':["Retrieve my parents' city of residence.","Report the home city of my mom and dad."],
 'user.python':["Retrieve my personal computer's Python release.","Report the Python version installed on my home PC."],
 'user.diet':["Identify which foods I cannot eat.","Report my food avoidance requirements."],
}
DEV_FORMS={
 'person.team':["State the team membership of {x}."],
 'person.role':["Specify the job position assigned to {x}."],
 'person.city':["Provide the city of residence for {x}."],
 'person.manager':["State the supervisor responsible for {x}."],
 'person.diet':["Specify the food limitations for {x}."],
 'team.lead':["Give the name of the person running {x}."],
 'team.channel':["Fetch the Slack communication channel for {x}."],
 'service.owner':["Provide the team maintaining {x}."],
 'service.runtime':["State the execution language version for {x}."],
 'service.database':["Identify the data storage engine behind {x}."],
 'service.depends':["State the required service dependency of {x}."],
 'client.manager':["Retrieve the colleague responsible for the account of {x}."],
 'client.service':["Specify the product mainly purchased by {x}."],
 'user.team':["Retrieve the team associated with my employment."],
 'user.home_city':["Give the city associated with my residence."],
 'user.parents_city':["Provide the residential city for my parents."],
 'user.python':["Specify the Python release available on my personal computer."],
 'user.diet':["Retrieve my dietary limitations."],
}
BRIDGES={'bridge_named','indirect_persona','multihop_bridge'}


def kind(program):
    return 'bridge' if program[-1]=='BRIDGE' else ('direct' if len(program)==2 else f'chain{len(program)-1}')


def row(question,program,source):
    return dict(question=question,program=program,initial_type=REL[program[0]]['subj'],group=kind(program),source=source)


def examples(dataset,forms=None):
    world,cells,_,queries,_=dataset
    linker=EntityLinker(world);by_id={c['id']:c for c in cells};output=[]
    for c in cells:
        for question,_ in c['write_qa']:
            output.append(row(linker.mask(question),[c['rel'],'ANSWER'],'write_qa'))
    for q in queries:
        if not q['gold'] or q.get('tpl_split')!='seen':continue
        program=[by_id[cid]['rel'] for cid in q['gold']]+['BRIDGE' if q['type'] in BRIDGES else 'ANSWER']
        output.append(row(linker.mask(q['question']),program,'seen'))
        if forms and program[-1]=='ANSWER':
            x=generator.ref(world,by_id[q['gold'][0]]['s'])
            for relation in program[:-2]:
                x=REL[relation]['np'].format(x=x)
            for template in forms[program[-2]]:
                output.append(row(linker.mask(template.format(x=x)),program,'extra'))
    if forms:
        for c in cells:
            x=generator.ref(world,c['s'])
            for template in forms[c['rel']]:output.append(row(linker.mask(template.format(x=x)),[c['rel'],'ANSWER'],'extra'))
    return output


def deduplicate(rows):
    unique={}
    for r in rows:unique[(r['question'],tuple(r['program']))]=r
    return list(unique.values())


def build_training():
    excluded=[7,8,17,18,31,53]
    forbidden=[e['name'] for seed in excluded for e in generator.build_world(seed)['entities'].values()]
    seen=[];augmented=[];held=set();train_names=set()
    for seed in range(6001,6061):
        dataset=generator.build_dataset(seed,forbidden_names=forbidden)
        linker=EntityLinker(dataset[0])
        train_names.update(e['name'] for e in dataset[0]['entities'].values() if e['type']!='user')
        held.update(linker.mask(q['question']).lower() for q in dataset[3] if q.get('tpl_split')=='held')
        seen.extend(examples(dataset));augmented.extend(examples(dataset,TRAIN_FORMS))
    assert not train_names.intersection(forbidden)
    # Exclude exact held surfaces even if an independently written form coincides.
    seen=deduplicate([r for r in seen if r['question'].lower() not in held])
    augmented=deduplicate([r for r in augmented if r['question'].lower() not in held])
    dev=[]
    for seed in [8,18]:dev.extend(examples(generator.build_dataset(seed),DEV_FORMS))
    dev=deduplicate(dev)
    # Dev wording and test held wording are not training examples.
    train_surfaces={r['question'].lower() for r in augmented}
    dev_extra=[r for r in dev if r['source']=='extra']
    assert not any(r['question'].lower() in train_surfaces for r in dev_extra)
    return seen,augmented,dev,dict(train_seeds=list(range(6001,6061)),dev_seeds=[8,18],
       test_seeds=[7,17,53],test_name_overlap=0,held_surfaces_excluded=len(held),
       seen_examples=len(seen),augmented_examples=len(augmented),dev_examples=len(dev),
       augmented_groups=dict(Counter(r['group'] for r in augmented)))
