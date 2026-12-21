"""Rebuild the controlled study report and figures from saved raw predictions."""
import argparse
import gzip
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from run_controlled import dump,load_lines,summarize,digest

ROOT=Path(__file__).resolve().parent
GROUPS=["direct","paraphrase","multihop_2","multihop_3","multihop_4","bridge_named","indirect_persona","multihop_bridge","POSITIVE","NEGATIVE","ALL"]
LABELS=["Прямые","Перефразы","2 факта","3 факта","4 факта","Именованный мостик","Персональные косвенные","Цепочка + мостик","Все позитивные","Негативы","Все"]


def percent(value):return f"{100*value:.1f}%"


def table(headers,rows):
    return "| "+" | ".join(headers)+" |\n|"+"|".join("---" for _ in headers)+"|\n"+"".join("| "+" | ".join(str(x) for x in row)+" |\n" for row in rows)


def read_study(folder):
    result={}
    for path in folder.glob("raw_*.jsonl"):
        content=path.read_text(encoding="utf-8")
        if not content.endswith("\n"):continue
        rows=[json.loads(line) for line in content.splitlines()]
        expected=500 if path.stem.endswith("_oracle") else 600
        if len(rows)!=expected:continue
        result[path.stem[4:]]=dict(rows=rows,summary=summarize(rows))
    if result:dump(folder/"summary.json",{k:v["summary"] for k,v in result.items()})
    return result


def paired(first,second,positive=True):
    a={row["id"]:row for row in first if not positive or row["gold"]}
    b={row["id"]:row for row in second if not positive or row["gold"]}
    ids=sorted(set(a)&set(b))
    delta=np.array([int(a[key]["ok"])-int(b[key]["ok"]) for key in ids])
    rng=np.random.default_rng(20261221)
    samples=rng.choice(delta,size=(2000,len(delta)),replace=True).mean(axis=1)
    return dict(n=len(ids),difference=float(delta.mean()),low=float(np.quantile(samples,0.025)),
                high=float(np.quantile(samples,0.975)),wins=int((delta==1).sum()),losses=int((delta==-1).sum()))


def figure(study,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    names=["lora_multi","text_multi","both_multi"]
    labels=["LoRA","Текст","LoRA + текст"]
    selected=["direct","paraphrase","multihop_2","multihop_3","multihop_4","bridge_named","indirect_persona","multihop_bridge"]
    selected_labels=LABELS[:8]
    matrix=np.array([[100*study[name]["summary"][key]["acc"] for key in selected] for name in names])
    fig,ax=plt.subplots(figsize=(12,3.8),layout="constrained")
    im=ax.imshow(matrix,vmin=0,vmax=100,cmap="YlGnBu",aspect="auto")
    ax.set_xticks(range(len(selected)),selected_labels,rotation=25,ha="right")
    ax.set_yticks(range(3),labels)
    for i in range(3):
        for j in range(len(selected)):
            ax.text(j,i,f"{matrix[i,j]:.1f}",ha="center",va="center",color="white" if matrix[i,j]>55 else "black")
    ax.set_title("Одинаковые адресация и контроллер; исходный checkpoint, мир 7")
    fig.colorbar(im,ax=ax,label="Точность, %",shrink=0.8)
    fig.savefig(output/"frozen_comparison.png",dpi=180)
    fig.savefig(output/"frozen_comparison.svg")
    plt.close(fig)
    planned=read_study(ROOT/"runs/planned_seed7")
    structured=read_study(ROOT/"runs/structured_seed7")
    if "lora_planned" in planned and "kv_planned" in structured:
        series=[study["lora_multi"],study["text_multi"],study["both_multi"],planned["lora_planned"],structured["kv_planned"]]
        values=[100*s["summary"]["ALL"]["acc"] for s in series]
        fig,ax=plt.subplots(figsize=(10,4.2),layout="constrained")
        bars=ax.bar(range(5),values,color=["#2563eb","#94a3b8","#38bdf8","#16a34a","#16a34a"])
        ax.set_xticks(range(5),["LoRA\nисходный reader","Текст через LLM\nисходный reader","LoRA + текст\nисходный reader","LoRA\nканонический доступ","KV\nканонический доступ"])
        ax.set_ylim(0,100);ax.set_ylabel("Правильные ответы, %")
        ax.set_title("Тот же мир, 600 вопросов: носитель и контроллер")
        ax.axvline(2.5,color="#64748b",linestyle="--",linewidth=1)
        for bar,value,item in zip(bars,values,series):
            ax.text(bar.get_x()+bar.get_width()/2,value+2,f"{value:.1f}%\n{item['summary']['ALL']['correct']}/600",ha="center",va="bottom")
        ax.spines[["right","top"]].set_visible(False)
        fig.savefig(output/"controller_comparison.png",dpi=180)
        fig.savefig(output/"controller_comparison.svg")
        plt.close(fig)
    # Matplotlib emits trailing spaces inside multiline path attributes.
    for path in output.glob("*_comparison.svg"):
        path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())+"\n",
                        encoding="utf-8",newline="\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",default="experiments/controlled_memory")
    parser.add_argument("--archive-raw",action="store_true")
    args=parser.parse_args()
    output=ROOT/args.out;output.mkdir(parents=True,exist_ok=True)
    frozen_dir=ROOT/"runs/controlled_memory"
    frozen=read_study(frozen_dir)
    if not all(name in frozen for name in ["lora_multi","text_multi","both_multi","lora_single","text_single","both_single"]):
        raise SystemExit("The six main frozen conditions are incomplete")
    metadata=json.loads((frozen_dir/"metadata.json").read_text())
    regression=json.loads((frozen_dir/"regression.json").read_text())
    assert regression["differences"]==[]
    md="# Контрольное исследование памяти — 21 декабря 2026\n\n"
    md+="Фиксированы факты, базовая модель, банк v2, адресатор и исходный HybridReader. "
    md+="Различается источник содержимого выбранной ячейки: LoRA, текст или оба канала. "
    md+="Исходный LoRA-метод воспроизвёл все 600 прежних текстов ответов.\n\n"
    md+="Основной вывод: исследовательский бюджет следует направить на чтение и переходы между ячейками. "
    md+="LoRA остаётся исследуемым носителем по исходному заданию, "
    md+="но сильный структурированный KV-контроль не показывает её преимущества при известной схеме. "
    md+="Текст сохраняется как обязательный контроль; простое одновременное включение двух каналов ухудшает среднее качество. "
    md+="Ниже отдельно приведены фиксированный контроль, обучающая проба и исследовательская смена контроллера.\n\n"
    md+="## 1. Основное сравнение на сохранённом мире\n\n"
    methods=["lora_single","lora_multi","text_single","text_multi","both_single","both_multi"]
    md+=table(["Метод","Позитивные","Негативы","Все"],[[name]+[percent(frozen[name]["summary"][key]["acc"]) for key in ["POSITIVE","NEGATIVE","ALL"]] for name in methods])
    md+="\nРазбивка многораундовых вариантов:\n\n"
    md+=table(["Задачи","LoRA","Текст","Оба"],[[label]+[percent(frozen[name]["summary"][key]["acc"]) for name in ["lora_multi","text_multi","both_multi"]] for key,label in zip(GROUPS,LABELS)])
    md+="\n![Сравнение фиксированных каналов](frozen_comparison.png)\n\n"
    md+="Сравнение на одном мире и искусственно обученной модели не устанавливает превосходство над обычным RAG на готовой LLM. "
    md+="Текстовый вариант является многораундовой памятью с тем же контроллером, а не произвольной реализацией RAG.\n\n"
    comparisons={}
    for first,second in [("lora_multi","lora_single"),("lora_multi","text_multi"),("both_multi","lora_multi"),("lora_multi","lora_bm25")]:
        if first not in frozen or second not in frozen:continue
        comparisons[first+" minus "+second]=paired(frozen[first]["rows"],frozen[second]["rows"])
    md+="Парные разницы на позитивных вопросах. Интервалы пересэмплируют вопросы одного мира; "
    md+="они не отражают вариацию между независимыми мирами и пользователями.\n\n"
    md+=table(["Сравнение","Разница, п.п.","95% интервал, п.п.","Выигрыши / проигрыши"],
              [[key,f"{100*row['difference']:.1f}",f"[{100*row['low']:.1f}; {100*row['high']:.1f}]",f"{row['wins']} / {row['losses']}"] for key,row in comparisons.items()])
    dump(output/"paired_comparisons.json",comparisons)
    md+="\n## 2. Где теряется качество\n\n"
    address=json.loads((frozen_dir/"addressing.json").read_text())
    md+="Офлайн-адресация на правильных предыдущих значениях (диагностика, top-1):\n\n"
    md+=table(["Задача / шаг","Наблюдений","Гибрид","BM25"],
              [[key,row["n"],percent(row["hybrid"]/row["n"]),percent(row["bm25"]/row["n"])] for key,row in address.items() if key.startswith("multihop_")])
    md+="\nПравильные имена на промежуточных шагах делают маршрутизацию цепочек сильной. "
    md+="Это объясняет, почему исправление сгенерированных переходов сейчас важнее расширения top-k.\n\n"
    oracle_methods=[name for name in ["lora_oracle","text_oracle","both_oracle"] if name in frozen]
    if oracle_methods:
        md+=table(["Канал","Рабочая адресация: позитивные","Золотой маршрут: позитивные"],
                  [[name.split("_")[0],percent(frozen[name.replace("oracle","multi")]["summary"]["POSITIVE"]["acc"]),percent(frozen[name]["summary"]["POSITIVE"]["acc"])] for name in oracle_methods])
        md+="\nOracle меняет маршрутизацию, но оставляет сгенерированные шаги и правила остановки reader. "
        md+="Поэтому это диагностическая интервенция, а не строгий максимум точности.\n\n"
    diagnostic_path=frozen_dir/"diagnostic_summary.json"
    if diagnostic_path.exists():
        diagnostic=json.loads(diagnostic_path.read_text())
        md+="### Каноническое чтение 206 фактов\n\n"
        md+=table(["Канал","Правильно / всего","Точность"],[[mode,f"{diagnostic['canonical/'+mode+'/ALL']['correct']} / {diagnostic['canonical/'+mode+'/ALL']['n']}",percent(diagnostic['canonical/'+mode+'/ALL']['acc'])] for mode in ["lora","text","both"]])
        md+="\n### Последний факт при готовых правильных промежуточных шагах\n\n"
        md+=table(["Задача","LoRA","Текст","Оба"],[[label]+[percent(diagnostic["gold_previous_steps/"+mode+"/"+key]["acc"]) for mode in ["lora","text","both"]] for key,label in zip(GROUPS[2:5],LABELS[2:5])])
        md+="\n### Применение мостика, когда правильный факт уже дан в Steps\n\n"
        keys=[key for key in diagnostic if key.startswith("gold_fact_then_bridge/base/")]
        md+=table(["Задача","Правильно / всего","Точность"],[[key.split("/")[-1],f"{diagnostic[key]['correct']} / {diagnostic[key]['n']}",percent(diagnostic[key]["acc"])] for key in keys])
    md+="\n## 3. Небольшой обучающий эксперимент\n\n"
    probe_dir=ROOT/"runs/reading_probe"
    probe=json.loads((probe_dir/"protocol.json").read_text()) if (probe_dir/"protocol.json").exists() else None
    if probe:
        curve=json.loads((probe_dir/"learning_curve.json").read_text())
        md+=f"Обучение на {probe['train_examples']} примерах миров 5001–5012, только seen-шаблоны; "
        md+="имена миров 7, 8, 17, 31 исключены. Dev-мир 8 выбирает checkpoint. "
        md+=f"Бюджет: {probe['steps']} шагов, batch={probe['batch_size']}, lr={probe['learning_rate']}, "
        md+=f"время обновлений {probe.get('training_seconds',0):.1f} с.\n\n"
        md+=table(["Шаг","Dev: все","Извлечение ответа","Промежуточный шаг","Мостик"],
                  [[row["step"],percent(row["accuracy"]),percent(row["by_kind"]["answer"]["accuracy"]),percent(row["by_kind"]["step"]["accuracy"]),percent(row["by_kind"]["bridge"]["accuracy"])] for row in curve["history"]])
        md+="\nОбновлена копия общей модели, а не факты тестового мира. Это отдельная интервенция "
        md+="в навык чтения. Старый банк к этому checkpoint не применяется.\n\n"
        transfer_rows=[]
        for seed in [7,17,31]:
            directory=ROOT/f"runs/transfer_seed{seed}"
            transfer=read_study(directory)
            if not all(name in transfer for name in ["text_single","text_multi"]):continue
            for name in ["text_single","text_multi"]:
                s=transfer[name]["summary"]
                transfer_rows.append([seed,name,percent(s["POSITIVE"]["acc"]),percent(s["NEGATIVE"]["acc"]),percent(s["ALL"]["acc"])])
        md+=table(["Мир","Метод после обучения reader","Позитивные","Негативы","Все"],transfer_rows)
        md+="\nУ текстового reader однораундовый и многораундовый варианты дают одинаковые ответы: "
        md+="само обучение копированию факта ещё не обучило устойчивому переносу промежуточных имён. "
        md+="Улучшение на мире 7 составляет 24.0% → 48.8% по всем вопросам, но не закрывает многошаговый разрыв.\n\n"
        retention=probe_dir/"standin.json"
        if retention.exists():
            after=json.loads(retention.read_text())
            before=json.loads((ROOT/"results_final/standin.json").read_text())
            md+="Проверка побочных изменений на тех же фиксированных выборках `check_standin.py` "
            md+="(обычно 40 вопросов на строку; это диагностические малые выборки):\n\n"
            md+=table(["Проверка","Исходная модель","После обучения"],
                      [[key,percent(before[key]),percent(after[key])] for key in after if key in before])
            md+="\nДообучение общей модели имеет цену: часть прежних знаний и цепочек из весов забывается. "
            md+="Поэтому эта проба показывает обучаемость чтения, но её checkpoint не заменяет исходный автоматически.\n\n"
    trained_dir=ROOT/"runs/trained_paired_seed17"
    trained=read_study(trained_dir)
    if trained:
        md+="\n## 4. Совместимый банк на дообученной модели, новый мир 17\n\n"
        md+="Банк записан заново тем же рецептом v2 на выбранном по dev checkpoint. "
        md+="Это новое согласованное сравнение каналов, а не применение старых адаптеров к другим весам.\n\n"
        md+=table(["Метод","Позитивные","Негативы","Все"],[[name]+[percent(result["summary"][key]["acc"]) for key in ["POSITIVE","NEGATIVE","ALL"]] for name,result in trained.items() if not name.endswith("oracle")])
        md+="\nЭто сравнение носителей внутри нового мира. Разницу с исходными 66.0% мира 7 нельзя считать "
        md+="эффектом дообучения LoRA: одновременно изменились мир и записанный банк. "
        md+="Влияние общего обучения на текст проверяется отдельно на том же мире 7.\n"
        path=trained_dir/"diagnostic_summary.json"
        if path.exists():
            d=json.loads(path.read_text())
            md+="\nКаноническое чтение нового банка (213 фактов):\n\n"
            md+=table(["Канал","Правильно / всего","Точность"],
                      [[mode,f"{d['canonical/'+mode+'/ALL']['correct']} / {d['canonical/'+mode+'/ALL']['n']}",percent(d['canonical/'+mode+'/ALL']['acc'])] for mode in ["lora","text","both"]])
    planned_dirs=[ROOT/f"runs/planned_seed{seed}" for seed in [7,17]]
    structured_dir=ROOT/"runs/structured_seed7"
    for folder in planned_dirs:
        planned=read_study(folder)
        if not planned:continue
        plan_meta=json.loads((folder/"metadata.json").read_text())
        if plan_meta["world_seed"]==7:
            structured=read_study(structured_dir)
            if structured:
                kv_meta=json.loads((structured_dir/"metadata.json").read_text())
                assert all(kv_meta[key]==plan_meta[key] for key in ["model_sha256","data_sha256"])
                planned.update(structured)
        md+=f"\n## Отдельная исследовательская абляция: канонический доступ, мир {plan_meta['world_seed']}\n\n"
        md+="Малый обученный планировщик определяет число чтений и необходимость мостика. "
        md+="Выбранная ячейка получает короткий канонический вопрос, её сгенерированный ответ задаёт следующую сущность. "
        md+="Золотые ячейки, промежуточные значения и ответы при работе не доступны. "
        md+="Здесь также изменены проверки: нужна связанная сущность, fuzzy-only совпадения отклоняются, "
        md+="отсутствие отношения проверяется по индексу. Это иной контроллер, поэтому его прирост нельзя целиком приписать носителю или планировщику.\n\n"
        md+=table(["Задачи","LoRA","Текст через LLM","Оба","Структурированный KV"],
                  [[label]+[percent(planned[mode+"_planned"]["summary"][key]["acc"]) if mode+"_planned" in planned else "—" for mode in ["lora","text","both","kv"]] for key,label in zip(GROUPS,LABELS)])
        md+=f"\nТочность плана на позитивных вопросах: {percent(plan_meta['plan_positive_accuracy'])}. "
        md+="Отказ от fuzzy-связей удобен на текущих негативах, но позитивы с опечатками и алиасами здесь не проверялись. "
        md+="Планировщик использует фиксированную грамматику и схему; это не подтверждение универсального рассуждения.\n"
        if plan_meta["world_seed"]==7:
            change=paired(planned["lora_planned"]["rows"],frozen["lora_multi"]["rows"])
            md+=f"\nОтносительно исходного LoRA multi: позитивные +{100*change['difference']:.1f} п.п., "
            md+=f"{change['wins']} парных выигрышей и {change['losses']} проигрышей. "
            md+="Обычные цепочки: 97/120 вместо 61/120; перефразы при этом ухудшились с 78/90 до 61/90. "
            md+="Этот обмен требует проверки на новых мирах и дальнейшего обучения плана, а не безусловной замены прежнего reader.\n"
            md+="\n![Сравнение носителя и контроллера](controller_comparison.png)\n"
        if "kv_planned" in planned:
            lora_rows=planned["lora_planned"]["rows"]
            kv_rows=planned["kv_planned"]["rows"]
            assert [r["id"] for r in lora_rows]==[r["id"] for r in kv_rows]
            identical=sum(a["pred"]==b["pred"] for a,b in zip(lora_rows,kv_rows))
            md+=f"\nKV возвращает значение выбранного факта из структурированной записи без декодирования в LLM. "
            md+=f"С LoRA совпало {identical}/600 текстов конечных ответов. "
            md+="Это поле записи, а не правильный ответ тестового вопроса; маршрут, план и применение мостика остаются рабочими. "
            md+="Такой baseline показывает, что на известной схеме извлечение из параметров само по себе пока не улучшило результат. "
            md+="В этом контроллере LoRA декодирует значение, после чего оба backend передают один и тот же текст следующему шагу; "
            md+="скрытое состояние LoRA между чтениями не переносится. Поэтому равенство с идеальным чтением KV здесь ожидаемо "
            md+="и не проверяет возможную пользу другого, нативного механизма работы с параметрами. "
            md+="Это не обычный RAG на произвольных документах: при переходе к свободному тексту сначала понадобится выделение фактов.\n"
    md+="\n## 5. Стоимость и ограничения измерения\n\n"
    md+=f"Содержимое 206 канонических фактов: {metadata['content_bytes']} байт без индекса. "
    md+=f"Банк v2: {metadata['bank_bytes']} байт, {metadata['parameters_per_cell']} параметров на факт. "
    md+="Базовая модель, адресатор и метаданные общие; текущий адресный индекс уже содержит текстовые поля, "
    md+="поэтому LoRA-банк является дополнительным объёмом к этой общей инфраструктуре.\n\n"
    shared=[ROOT/"ckpt_final/model.safetensors",ROOT/"ckpt_final/tokenizer.json",ROOT/"data/world.json",
            ROOT/"data/cells.jsonl",frozen_dir/"classifier.joblib"]
    md+=table(["Сохранённый общий артефакт","Байт"],[[str(path.relative_to(ROOT)),path.stat().st_size] for path in shared])
    md+="\nЭто физические размеры поставленных файлов; `cells.jsonl` содержит также данные записи и значения фактов. "
    md+="Они не являются минимальным возможным размером индекса. Текстовый/KV backend не нуждается в файле банка. "
    md+="Подготовка адресатора исходного запуска заняла "
    md+=f"{metadata['classifier_fit_seconds']:.1f} с; загрузка модели с банком — {metadata['model_load_seconds']:.1f} с. "
    md+="Эти расходы запуска отделены от тёплой задержки ответа и тоже измерялись во время фоновой работы.\n\n"
    md+=f"Историческое время записи исходного банка по сохранённым логам: {metadata['historical_bank_write_seconds']:.1f} с. "
    md+="Это прежнее измерение, его нельзя напрямую сравнивать с новым временем другого процесса.\n\n"
    timing_path=frozen_dir/"timing_summary.json"
    if timing_path.exists():
        timing=json.loads(timing_path.read_text())
        md+=f"Отдельный замер без обучения в фоне: {timing['queries']} вопросов, {timing['repeats']} повтора, условия чередуются.\n\n"
        md+=table(["Метод","Среднее, мс","p50 / p95, мс","Forward / вопрос","Обработанные позиции"],
                  [[name,f"{1000*row['seconds']:.1f}",f"{1000*row['latency_p50']:.1f} / {1000*row['latency_p95']:.1f}",f"{row['forward_calls']:.2f}",f"{row['input_positions']:.1f}"] for name,row in timing["methods"].items()])
        md+="\nЭто равновесная стратифицированная выборка задач, а не случайные 48 из 600. "
        md+="Оценка среднего времени с весами исходных 600 вопросов:\n\n"
        md+=table(["Метод","Время ответа, мс","CPU, мс","Forward / вопрос","Обработанные позиции"],
                  [[name,f"{1000*row['seconds']:.1f}",f"{1000*row['cpu_seconds']:.1f}",f"{row['forward_calls']:.2f}",f"{row['input_positions']:.1f}"] for name,row in timing["weighted_full_mix"].items()])
        md+="\nБолее быстрый отказ ошибающегося reader не является выигрышем при одинаковом качестве. "
        md+="Измерены текущие реализации: исходный HybridReader пересчитывает префикс на каждом токене. "
        md+="Эти числа не переносятся напрямую на GPU, API или оптимизированный RAG с KV-cache.\n"
    else:md+="Сравнительный замер задержек ещё не завершён. Времена из параллельных прогонов не используются для вывода о быстродействии.\n"
    binding=ROOT/"runs/controlled_seed17/lora_bank.manifest.json"
    if binding.exists():
        bound=json.loads(binding.read_text())
        md+=f"\nНовый банк: записано {bound['written']}/{bound['cells']} ячеек. "
        md+="Во время записи произошёл длительный разрыв сеанса; таймеры отдельных ячеек включили эту паузу. "
        md+="Их сумма сохранена в сырых логах, но непригодна для оценки стоимости записи. "
        md+="Часть работы выполнялась параллельно; изолированный полный замер записи нового банка остаётся открытой задачей.\n"
    write_benchmark=ROOT/"runs/write_benchmark/summary.json"
    if write_benchmark.exists():
        cost=json.loads(write_benchmark.read_text())
        md+=f"\nПовторный изолированный замер записи на {cost['n']} заранее выбранных случайных фактах мира 17 "
        md+="на обученной модели (тот же рецепт v2, два CPU-потока):\n\n"
        md+=table(["Операция","Наблюдаемое время"],[
            ["Обучение пяти ячеек",f"{cost['lora_seconds']:.2f} с wall / {cost['lora_cpu_seconds']:.2f} с CPU"],
            ["Среднее обучение одной ячейки",f"{cost['lora_seconds']/cost['n']:.2f} с"],
            ["Сериализация и flush банка из пяти ячеек",f"{1000*cost['lora_serialization_seconds']:.2f} мс"],
            ["Запись и flush пяти структурированных фактов",f"{1000*cost['structured_write_seconds']:.2f} мс"],
            ["Общая подготовка модели и locality probes",f"{cost['setup_seconds']:.2f} с"]])
        md+="\nЭто малая выборка стоимости записи, без экстраполяции на полный банк. "
        md+="Создание общего адресного индекса и его обучение исключены из обеих операций.\n"
    md+="\n## 6. Соответствие исходной задаче\n\n"
    md+="Исследовательская тема остаётся адресацией и многораундовым чтением уже записанных ячеек. "
    md+="Текстовый канал нужен как контроль вклада параметрического представления. "
    md+="Обучение общей модели на чтение и Steps — подготовка экспериментальной платформы, а не само по себе новый механизм памяти.\n\n"
    md+="Чтобы выбирать дальнейшее обучение, нужно учитывать одновременно: выигрыш реальной адресации, "
    md+="остаток ошибок при золотом маршруте, каноническое чтение, применение мостиков и фактическую обучающую пробу. "
    md+="Эти диагностические разницы не складываются в независимые проценты ошибок и не гарантируют такой же прирост после будущего обучения.\n\n"
    md+="### Что улучшать дальше\n\n"
    md+="1. **Основной эксперимент — многораундовый доступ к фиксированному LoRA-банку.** "
    md+="Обучать выбор следующего отношения, число чтений и остановку на иных мирах; отдельно штрафовать неверные имена. "
    md+="Вести контроль на новых мирах и новых формулировках, включая алиасы и опечатки. Ячейки во время этого сравнения не переписывать. "
    md+="Обучение внешнего планировщика сохраняет совместимость уже записанного банка.\n"
    md+="2. **Общий навык применения мостиков и чтения.** Обучать его отдельно от новых фактов, "
    md+="с перемешиванием прежних задач против забывания. Любое обновление backbone требует совместимых заново записанных адаптеров.\n"
    md+="3. **Адресатор — точечно.** Гибридное ранжирование уже полезно относительно BM25, "
    md+="но замена маршрута золотым при прежнем reader даёт только 62.2% → 63.8% на позитивных. "
    md+="Поэтому очередное улучшение top-k без исправления чтения сейчас вряд ли главный источник прироста.\n"
    md+="4. **Запись LoRA — затем стоимость и устойчивость.** Канонические 206/206 уже читаются правильно; "
    md+="на этом пилоте нет основания в первую очередь тратить бюджет на ещё более точное запоминание тех же фактов. "
    md+="Есть основания уменьшать объём и время записи, исследовать обновления и проверять генерализацию чтения.\n"
    md+="5. **Оба носителя можно поддерживать как альтернативные backend.** "
    md+="Их безусловное совместное включение не стало лучшим методом. "
    md+="Решение о переключении нужно обучать на dev по наблюдаемой уверенности и стоимости; "
    md+="выбор по правильности тестового ответа запрещён. Эксперимент с таким переключателем пока не проведён.\n\n"
    md+="Для прикладного прототипа с нынешней известной схемой сильной исходной точкой служит KV: "
    md+="запись дешева и не требует обучения каждого факта. Для исследовательской работы следует сохранить "
    md+="параметрические ячейки и доказать вклад механизма многораундового доступа при фиксированном содержимом, "
    md+="параллельно измеряя отставание или выигрыш относительно того же механизма с KV и текстовым reader. "
    md+="Следующее обучение с наибольшим подтверждённым резервом здесь — план и устойчивые переходы; "
    md+="ожидаемый прирост от ещё не проведённого обучения не оценивается как гарантированный.\n\n"
    audit=output/"AUDIT.json"
    if audit.exists():
        verified=json.loads(audit.read_text())
        md+=f"Независимая сверка архивов: {verified['conditions']} условий, {verified['rows']} строк; "
        md+="проверены состав вопросов, сохранённые метки и exact match каждого ответа. "
        md+="Повтор без весов: `python scripts/verify_controlled_results.py`; результат — [AUDIT.json](AUDIT.json).\n\n"
    md+="Ограничения: маленькая синтетическая модель; ограниченное число миров и один training seed; "
    md+="фиксированная грамматика; исходные вопросы мира 7 уже использовались в прежней разработке. "
    md+="Текст и LoRA не получают тестовую разметку при обычном инференсе; золотые данные передаются только в обозначенной диагностике.\n"
    (output/"REPORT.md").write_text(md,encoding="utf-8")
    figure(frozen,output)
    if args.archive_raw:
        archive=output/"results";archive.mkdir(exist_ok=True)
        folders=[frozen_dir,probe_dir,trained_dir]+[ROOT/f"runs/transfer_seed{seed}" for seed in [7,17,31]]+planned_dirs+[structured_dir,ROOT/"runs/write_benchmark"]
        for folder in folders:
            if not folder.exists():continue
            destination=archive/folder.name;destination.mkdir(exist_ok=True)
            for path in folder.glob("*.json"):
                shutil.copy2(path,destination/path.name)
            for path in folder.glob("*.jsonl"):
                (destination/(path.name+".gz")).write_bytes(gzip.compress(path.read_bytes(),mtime=0))
        if binding.exists():shutil.copy2(binding,archive/"new_bank_manifest.json")
        for seed,directory in [(17,ROOT/"runs/controlled_seed17/data"),(31,ROOT/"runs/transfer_seed31/data")]:
            if not directory.exists():continue
            destination=archive/"datasets"/f"seed{seed}";destination.mkdir(parents=True,exist_ok=True)
            for path in directory.glob("*.json"):
                shutil.copy2(path,destination/path.name)
            for path in directory.glob("*.jsonl"):
                (destination/(path.name+".gz")).write_bytes(gzip.compress(path.read_bytes(),mtime=0))
        weights=[ROOT/"ckpt_final/model.safetensors",ROOT/"results_v2/lora_bank.pt",
                 probe_dir/"best_model/model.safetensors",ROOT/"runs/controlled_seed17/lora_bank.pt"]
        dump(output/"weights_manifest.json",dict(files=[dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=digest(path)) for path in weights if path.exists()],
             note="Weights are local/release artifacts, not included in Git. New bank must be complete before use."))
    print(str(output/"REPORT.md"))


if __name__=="__main__":main()
