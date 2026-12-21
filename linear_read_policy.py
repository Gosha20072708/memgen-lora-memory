"""Exploratory history-conditioned lexical action policy on the same supervision."""
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from read_policy import ACTIONS,action_mask
from templates import REL


class LinearReadPolicy:
    def __init__(self,C=10,class_weight=None):
        self.C=C;self.class_weight=class_weight;self.models={};self.fallback={};self.cache=None

    def _fit(self,texts,labels):
        if len(set(labels))==1:return labels[0]
        word=TfidfVectorizer(ngram_range=(1,2),norm=None,sublinear_tf=False)
        char=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5))
        X=hstack([word.fit_transform(texts),char.fit_transform(texts)]).tocsr()
        model=LogisticRegression(C=self.C,max_iter=2000,class_weight=self.class_weight).fit(X,labels)
        return word,char,model

    def fit(self,rows):
        from collections import defaultdict
        data=defaultdict(list);fallback=defaultdict(list)
        for r in rows:
            history=[];kind=r['initial_type']
            for action in r['program']:
                data[(tuple(history),kind)].append((r['question'],action))
                fallback[(len(history),kind)].append((r['question'],action))
                if action in REL:history.append(action);kind=REL[action]['obj'] or 'literal'
        for key,pairs in data.items():self.models[key]=self._fit(*zip(*pairs))
        for key,pairs in fallback.items():self.fallback[key]=self._fit(*zip(*pairs))
        return self

    def decide(self,question,history,current_type):
        entry=self.models.get((tuple(history),current_type),self.fallback.get((len(history),current_type)))
        if entry is None:return 'ANSWER',0.0
        if isinstance(entry,str):return entry,1.0
        word,char,model=entry
        p=model.predict_proba(hstack([word.transform([question]),char.transform([question])]).tocsr())[0]
        legal=action_mask([current_type],[len(history)])[0].numpy()
        scores=[prob if legal[ACTIONS.index(action)] else -1 for action,prob in zip(model.classes_,p)]
        index=int(np.argmax(scores))
        return str(model.classes_[index]),float(p[index])

    def program(self,question,initial_type):
        history=[];kind=initial_type;probabilities=[]
        for _ in range(5):
            action,p=self.decide(question,history,kind);probabilities.append(p)
            if action not in REL:return history+[action],probabilities
            history.append(action);kind=REL[action]['obj'] or 'literal'
        return history+['LIMIT'],probabilities


class ControlReadPolicy(LinearReadPolicy):
    """Learn READ/ANSWER/BRIDGE; keep the existing relation addresser frozen."""
    def fit(self,rows):
        from collections import defaultdict
        data=defaultdict(list);fallback=defaultdict(list)
        for r in rows:
            history=[];kind=r['initial_type']
            for action in r['program']:
                target='READ' if action in REL else action
                data[(tuple(history),kind)].append((r['question'],target))
                fallback[(len(history),kind)].append((r['question'],target))
                if action in REL:history.append(action);kind=REL[action]['obj'] or 'literal'
        for key,pairs in data.items():self.models[key]=self._fit(*zip(*pairs))
        for key,pairs in fallback.items():self.fallback[key]=self._fit(*zip(*pairs))
        return self

    def decide(self,question,history,current_type):
        entry=self.models.get((tuple(history),current_type),self.fallback.get((len(history),current_type)))
        if entry is None:return 'ANSWER',0.0
        if isinstance(entry,str):return entry,1.0
        word,char,model=entry
        p=model.predict_proba(hstack([word.transform([question]),char.transform([question])]).tocsr())[0]
        scores=[prob if action!='READ' or (len(history)<4 and current_type!='literal') else -1 for action,prob in zip(model.classes_,p)]
        index=int(np.argmax(scores))
        return str(model.classes_[index]),float(p[index])
