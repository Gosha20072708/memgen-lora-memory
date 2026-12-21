"""Build read-policy comparison and archive exact predictions/training examples."""
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from lm_format import is_correct
from report_controlled import paired,table,percent
from run_controlled import digest,dump,load_lines

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs/read_policy'
OUT=ROOT/'experiments/read_policy'


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def selected(rows,group):
    if group=='chains':return [r for r in rows if r['type']=='multihop']
    if group=='positive':return [r for r in rows if r['gold']]
    if group=='negative':return [r for r in rows if not r['gold']]
    if group=='all':return rows
    return [r for r in rows if r['group']==group]


def accuracy(rows):return sum(r['ok'] for r in rows)/len(rows)


def plot(studies):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained',sharey=True)
    for ax,(seed,methods) in zip(axes,studies.items()):
        groups=['paraphrase','multihop_2','multihop_3','multihop_4']
        x=np.arange(len(groups));width=.2
        for offset,name,label,color in [(-1.5,'current_lora','Текущий','#94a3b8'),(-.5,'augmented_lora','GRU + формулировки','#38bdf8'),(.5,'linear_lora','Лексическая joint-policy','#16a34a'),(1.5,'control_lora','READ/STOP, прежняя адресация','#f59e0b')]:
            vals=[100*accuracy(selected(methods[name],g)) for g in groups]
            bars=ax.bar(x+offset*width,vals,width,label=label,color=color)
            for bar,value in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,value+1,f'{value:.0f}',ha='center',fontsize=8)
        ax.set_xticks(x,['Перефразы','2 факта','3 факта','4 факта']);ax.set_ylim(0,110)
        ax.set_title(f'Мир {seed}: фиксированы backbone и банк')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Правильные ответы, %');axes[0].legend(fontsize=8,loc='lower left')
    fig.savefig(OUT/'comparison.png',dpi=180);fig.savefig(OUT/'comparison.svg')
    path=OUT/'comparison.svg'
    path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    before=read(RUN/'frozen_before.json');after=read(RUN/'frozen_after_evaluation.json')
    if before!=after or any(digest(ROOT/path)!=sha for path,sha in before.items()):raise RuntimeError('Frozen weights changed')
    selection=read(RUN/'selection.json');protocol=read(RUN/'protocol.json')
    primary=selection['primary'];studies={};comparisons={}
    md='# Обучение политики чтения при фиксированных LoRA-ячейках\n\n'
    md+='Основной GRU-опыт улучшил цепочки во всех трёх проверенных мирах, но не дал устойчивого выигрыша на перефразах: два мира улучшились, исходный ухудшился. Одновременное надёжное улучшение обоих типов пока не достигнуто; полной замены текущего контроллера эти результаты не обосновывают.\n\n'
    overview=[]
    for seed in [7,17,53]:
        directory=RUN/f'eval{seed}'
        a=load_lines(directory/('raw_augmented_lora.jsonl' if seed!=53 else 'raw_augmented_kv.jsonl'))
        b=load_lines(ROOT/f'runs/planned_seed{seed}/raw_lora_planned.jsonl') if seed!=53 else load_lines(directory/'raw_current_kv.jsonl')
        overview.append([seed]+[f"{sum(r['ok'] for r in selected(b,g))} → {sum(r['ok'] for r in selected(a,g))} / {len(selected(a,g))}" for g in ['paraphrase','chains']]+[f"{percent(accuracy(b))} → {percent(accuracy(a))}"])
    md+=table(['Мир','Перефразы: текущий → GRU','Цепочки: текущий → GRU','Все вопросы'],overview)+'\n'
    md+='Обучались только внешние policies. Они видят замаскированный вопрос, тип текущей сущности и историю отношений. '
    md+='Значения фактов, правильные ответы и тестовые пути ей при работе не передаются. '
    md+='GRU и лексическая joint-policy выбирают отношение либо ANSWER/BRIDGE; control-policy выбирает READ/ANSWER/BRIDGE, сохраняя прежний адресатор отношений. Каноническое декодирование факта и применение мостика сохранены.\n\n'
    md+=f"Training worlds: 6001–6060; {protocol['seen_examples']} уникальных seen-примеров или {protocol['augmented_examples']} с дополнительными формулировками. "
    md+=f"Dev: {protocol['dev_examples']} примеров миров 8/18, отдельные дополнительные формулировки. "
    md+='Исходные held-вопросы не используются для обучения/выбора checkpoint. Дополнительные формы — явно добавленный supervision.\n\n'
    md+=f"До первого тестового rollout по dev выбран основной вариант **{primary}**. Для каждого варианта — 1500 шагов, batch=96, lr=0.001, seed=42, два CPU-потока.\n\n"
    manifest=[]
    md+=table(['Вариант','Примеров','Параметров','Выбранный шаг','Dev macro program','Время обновлений, с'],[
        [name,read(RUN/name/'learning_curve.json')['examples'],read(RUN/name/'learning_curve.json')['parameters'],
         torch.load(RUN/name/'policy.pt',weights_only=True)['step'],percent(selection['dev_scores'][name]),
         f"{read(RUN/name/'learning_curve.json')['training_seconds']:.1f}"] for name in ['seen','augmented']])
    for variant in ['linear','control']:
        info=read(RUN/variant/'selection.json')
        md+=f'\nПоследующий исследовательский опыт **{variant}**: те же augmented train/dev, после наблюдения смешанного результата основного GRU на мире 7. Выбор гиперпараметров только по dev; первоначальный GRU не переименовывается в заранее выбранный лучший метод.\n\n'
        if variant=='control':md+='Control dev-метрика — правильность всей последовательности READ/ANSWER/BRIDGE на золотых префиксах, без ошибки адресации. Она отличается от exact program GRU/linear и не является end-to-end качеством.\n\n'
        md+=table(['C','Баланс классов','Dev macro','Fit, с'],[[r['C'],r.get('class_weight'),percent(r['macro']),f"{r['seconds']:.2f}"] for r in info['trials']])
    for seed in [7,17,53,59,67]:
        data=ROOT/('data' if seed==7 else ('runs/controlled_seed17/data' if seed==17 else f'runs/read_policy/test{seed}'))
        questions=load_lines(data/'queries.jsonl');by_id={q['id']:q for q in questions}
        methods={path.stem[4:]:load_lines(path) for path in (RUN/f'eval{seed}').glob('raw_*.jsonl')}
        if seed in [7,17]:
            baseline=ROOT/f'runs/planned_seed{seed}'
            methods['current_lora']=load_lines(baseline/'raw_lora_planned.jsonl')
            kvbase=ROOT/'runs/structured_seed7' if seed==7 else baseline
            methods['current_kv']=load_lines(kvbase/'raw_kv_planned.jsonl')
            studies[seed]=methods
        for name,rows in methods.items():
            assert [r['id'] for r in rows]==[q['id'] for q in questions]
            assert all(r['ok']==is_correct(r['pred'],by_id[r['id']]['aliases']) and r['gold']==by_id[r['id']]['gold'] for r in rows)
        md+=f'\n## Мир {seed}, {len(questions)} вопросов\n\n'
        md+='Для мира 7 используется исходная модель/банк; для мира 17 — ранее созданная обученная копия и её ранее записанный банк. Оба набора заморожены.\n\n' if seed==7 else ''
        if seed in [53,59,67]:md+='Новый мир, только KV; LoRA-банк для него не создавался. Общая модель — исходный checkpoint.\n\n'
        columns=['paraphrase','multihop_2','multihop_3','multihop_4','chains','negative','all']
        md+=table(['Метод','Перефразы','2 факта','3 факта','4 факта','Все цепочки','Негативы','Все'],
                  [[name]+[percent(accuracy(selected(rows,g))) for g in columns] for name,rows in methods.items()])
        if seed in [7,17]:
            md+='\nДиагностика перефразов: правильная первая ячейка ещё не гарантирует правильную остановку/ответ. Совпадения ответа при неправильной траектории не включаются в число правильных первых чтений.\n\n'
            detail=[]
            for name in ['current_lora','augmented_lora','linear_lora','control_lora']:
                subset=selected(methods[name],'paraphrase')
                first=[r for r in subset if r['retrieved'] and r['retrieved'][0]==r['gold'][0]]
                detail.append([name,len(first),sum(not r['ok'] for r in first),sum(r['ok'] for r in subset)])
            md+=table(['Метод','Верная первая ячейка / 90','Ошибки после верного первого чтения','Верный ответ / 90'],detail)
        preferred='control' if seed in [7,17,67] else ('linear' if seed==59 else primary)
        suffix='_lora' if seed in [7,17] else '_kv'
        main=methods[preferred+suffix];baseline=methods['current'+suffix]
        deltas=[]
        for variant in ['seen','augmented','linear','control']:
            if variant+suffix not in methods:continue
            changes={g:paired(selected(methods[variant+suffix],g),selected(baseline,g),positive=False) for g in ['paraphrase','chains','all']}
            comparisons[f'{seed}/{variant}']=changes
            deltas.extend([[variant,g,f"{100*r['difference']:.1f}",f"{r['wins']} / {r['losses']}"] for g,r in changes.items()])
        md+='\nПарные изменения относительно текущего контроллера:\n\n'
        md+=table(['Policy','Выборка','Разница, п.п.','Выигрыши / проигрыши'],deltas)
        cells={c['id']:c for c in load_lines(data/'cells.jsonl')}
        programs=[]
        for r in main:
            if not r['gold']:continue
            expected=[cells[cid]['rel'] for cid in r['gold']]+['BRIDGE' if r['type'] in {'bridge_named','indirect_persona','multihop_bridge'} else 'ANSWER']
            actual=[d['action'] for d in r['decisions']]
            programs.append(actual==expected and r['retrieved']==r['gold'])
        md+=f"\nТочный выполненный program + путь на позитивных вопросах ({preferred}): {sum(programs)}/{len(programs)}.\n"
        if seed in [7,17]:
            for variant in ['seen','augmented','linear','control']:
                a=methods[variant+'_lora'];b=methods[variant+'_kv']
                md+=f"{variant}: совпало {sum(x['pred']==y['pred'] for x,y in zip(a,b))}/{len(questions)} конечных текстов LoRA и KV.\n\n"
        md+=f'\nЧетыре типа негативов ({preferred}):\n\n'
        md+=table(['Тип','Правильно / всего'],[[g,f"{sum(r['ok'] for r in main if r['subtype']==g)} / {sum(r['subtype']==g for r in main)}"]
                   for g in ['unknown_entity','near_miss','missing_attr','broken_chain']])
    md+='\n![Перефразы и цепочки](comparison.png)\n\n'
    timing=read(RUN/'timing_summary.json')
    md+='## Стоимость и ограничения\n\n'
    md+='Изолированный замер: те же 48 стратифицированных вопросов, два повтора, порядок методов перемешан; значения ниже взвешены под исходное распределение 600 вопросов. Энкодер policy заново запускается для каждого ответа, кеш между методами не используется.\n\n'
    md+=table(['Метод','Ответ, мс','CPU, мс','LM forward','LM входные позиции'],
              [[name,f"{1000*r['seconds']:.1f}",f"{1000*r['cpu_seconds']:.1f}",f"{r['forward_calls']:.2f}",f"{r['input_positions']:.1f}"] for name,r in timing['weighted_full_mix'].items()])
    md+='\nВремя включает внешнюю policy; forward/позиции относятся к основной LM. Файлы обоих backbone и обоих LoRA-банков побайтно неизменны: хеши до обучения, после обучения и после оценки совпадают.\n\n'
    md+='Это imitation learning на известной функциональной схеме, без RL и без изменения параметрических фактов. Новая policy и расширение данных проверены отдельными вариантами; разница не приписывается только архитектуре. Негативы с fuzzy-only именами отклоняются прежним правилом; позитивные алиасы/опечатки здесь не проверялись. Один training seed и несколько синтетических миров ограничивают обобщение результата.\n'
    md+='\nСледующий приоритет — отдельный контроль качества перефразов на более широком независимом dev-наборе формулировок и end-to-end rollout, включая остановку после верного первого чтения. Высокую точность на правильных dev-префиксах нельзя использовать как замену этой проверке. Исходные тестовые held-формы остаются вне fit; улучшать метрики переносом их в обучение нельзя.\n'
    (OUT/'REPORT.md').write_text(md,encoding='utf-8');dump(OUT/'paired_comparisons.json',comparisons)
    plot(studies)
    archive=OUT/'results';archive.mkdir(exist_ok=True)
    folders=[RUN]+[RUN/name for name in ['seen','augmented','linear','control']]+[RUN/f'{prefix}{seed}' for prefix in ['eval','test'] for seed in [7,17,53,59,67]]
    for folder in folders:
        if not folder.exists():continue
        dest=archive/('root' if folder==RUN else folder.name);dest.mkdir(exist_ok=True)
        for path in folder.glob('*.json'):shutil.copy2(path,dest/path.name)
        for path in folder.glob('*.jsonl'):(dest/(path.name+'.gz')).write_bytes(gzip.compress(path.read_bytes(),mtime=0))
    for name in ['seen','augmented']:
        path=RUN/name/'policy.pt'
        manifest.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),bytes=path.stat().st_size))
    for name in ['linear','control']:
        path=RUN/name/'policy.joblib';manifest.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),bytes=path.stat().st_size))
    dump(OUT/'policy_manifest.json',dict(files=manifest,primary=primary))
    dump(OUT/'frozen_integrity.json',dict(before=before,after=after,unchanged=True))
    print(OUT/'REPORT.md',flush=True)


if __name__=='__main__':main()
