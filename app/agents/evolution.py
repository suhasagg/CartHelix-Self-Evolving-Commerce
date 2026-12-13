"""Offline bounded recursive improvement; no commerce side effects."""
from itertools import islice
from app.agents.evaluator import evaluate,no_regression
from app.agents.ranking_policy import validate_policy
from app.rag.catalog import CatalogRetriever


def deterministic_candidates(policy,failures):
    weight=policy["budget_weight"]
    for delta in (0.25,-0.25,0.5,-0.5,1.0,-1.0):
        candidate={"budget_weight":round(min(2,max(0,weight+delta)),4)}
        if candidate!=policy:
            yield candidate


class RecursiveEvolutionEngine:
    def __init__(self,retriever=None,proposer=deterministic_candidates):
        self.retriever=retriever if retriever is not None else CatalogRetriever()
        self.proposer=proposer

    def evolve(self,training,validation,holdout,max_iterations=5,promote=False):
        if type(max_iterations) is not int or not 1<=max_iterations<=20:
            raise ValueError("max_iterations must be between 1 and 20")
        seen=set()
        for split in (training,validation,holdout):
            keys={q.strip().casefold() for q,_ in split}
            if not split or len(keys)!=len(split) or seen & keys:
                raise ValueError("Evaluation splits must be nonempty and disjoint")
            seen|=keys

        initial=self.retriever.store.load()
        best=initial["policy"]
        train=evaluate(self.retriever,best,training)
        valid=evaluate(self.retriever,best,validation)
        baseline={"training":train["accuracy"],"validation":valid["accuracy"]}
        trace=[]
        for i in range(max_iterations):
            winner=None
            failures=[r for r in train["rows"] if not r["correct"]]
            for candidate in islice(self.proposer(best.copy(),failures),12):
                try:
                    candidate=validate_policy(candidate)
                except ValueError:
                    continue
                if candidate==best:
                    continue
                ct=evaluate(self.retriever,candidate,training)
                cv=evaluate(self.retriever,candidate,validation)
                eligible=(ct["accuracy"]>train["accuracy"] and
                          cv["accuracy"]>=valid["accuracy"] and no_regression(valid,cv))
                trace.append({"iteration":i+1,"candidate":candidate,"training":ct["accuracy"],
                              "validation":cv["accuracy"],"eligible":eligible})
                if eligible and (winner is None or (ct["accuracy"],cv["accuracy"])>
                                 (winner[1]["accuracy"],winner[2]["accuracy"])):
                    winner=(candidate,ct,cv)
            if winner is None:
                break
            best,train,valid=winner

        # Holdout is never used to generate or select candidates.
        old_test=evaluate(self.retriever,initial["policy"],holdout)
        new_test=evaluate(self.retriever,best,holdout)
        passed=new_test["accuracy"]>=old_test["accuracy"] and no_regression(old_test,new_test)
        report={"baseline_version":initial["version"],"baseline":baseline,
                "selected_policy":best,"training":train["accuracy"],"validation":valid["accuracy"],
                "holdout_before":old_test["accuracy"],"holdout_after":new_test["accuracy"],
                "holdout_passed":passed,"candidates":trace,"promoted":False}
        if promote and best!=initial["policy"] and passed:
            report["promoted"]=True
            self.retriever.store.promote(best,initial["version"],report)
        return report
