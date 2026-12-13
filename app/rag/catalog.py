import json, re
from pathlib import Path
from app.agents.ranking_policy import PolicyStore, validate_policy

DATA=Path(__file__).parents[1]/"data/products.json"


class CatalogRetriever:
    def __init__(self, data_path=DATA, store=None):
        self.items=json.loads(Path(data_path).read_text())
        self.store=store if store is not None else PolicyStore()

    @property
    def policy(self):
        return self.store.load()["policy"]

    def search(self,q,k=5,policy=None):
        policy=self.policy if policy is None else validate_policy(policy)
        words=set(re.findall(r"[a-z0-9]+",q.lower()))
        budget=bool(words & {"cheap","budget","affordable","inexpensive"})
        candidates=[]
        for p in self.items:
            text=(p["name"]+" "+p["category"]+" "+p["description"]).lower()
            relevance=len(words & set(re.findall(r"[a-z0-9]+",text)))
            if not relevance:
                continue
            score=float(relevance)
            if budget:
                score+=policy["budget_weight"]/(1+p["price"]/100)
            candidates.append((score,p))
        candidates.sort(key=lambda x:x[0],reverse=True)
        return [p for _,p in candidates[:max(0,k)]]
