"""Validated, versioned, atomic local policy storage (single writer)."""
import json
import math
import os
import tempfile
from pathlib import Path

DEFAULT={"budget_weight":0.0}
POLICY=Path(__file__).parents[1]/"data/ranking_policy.json"


def validate_policy(policy):
    if not isinstance(policy,dict) or set(policy)!={"budget_weight"}:
        raise ValueError("Expected only budget_weight")
    w=policy["budget_weight"]
    if type(w) not in (int,float) or not 0<=w<=2 or not math.isfinite(w):
        raise ValueError("budget_weight must be finite and between 0 and 2")
    return {"budget_weight":float(w)}


class PolicyStore:
    def __init__(self,path=None):
        self.path=Path(path or os.getenv("CARTHELIX_POLICY_PATH") or os.getenv("AXIOMCART_POLICY_PATH",str(POLICY)))

    def load(self):
        try:
            state=json.loads(self.path.read_text())
        except FileNotFoundError:
            return {"version":0,"policy":DEFAULT.copy(),"history":[]}
        if type(state["version"]) is not int or state["version"]<0 or not isinstance(state["history"],list):
            raise ValueError("Invalid policy state")
        state["policy"]=validate_policy(state["policy"])
        return state

    def promote(self,policy,expected_version,report):
        current=self.load()
        if current["version"]!=expected_version:
            raise RuntimeError("Policy version changed; rerun evaluation")
        policy=validate_policy(policy)
        if policy==current["policy"]:
            return current
        previous={"version":current["version"],"policy":current["policy"],"report":current.get("report")}
        state={"version":current["version"]+1,"policy":policy,
               "history":current["history"]+[previous],"report":report}
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temp=None
        try:
            with tempfile.NamedTemporaryFile(mode="w",dir=self.path.parent,delete=False) as handle:
                temp=Path(handle.name)
                json.dump(state,handle,indent=2,allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp,self.path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return state

    def rollback(self,version):
        current=self.load()
        entry=next((x for x in current["history"] if x["version"]==version),None)
        if entry is None:
            raise ValueError("Unknown historical version")
        return self.promote(entry["policy"],current["version"],{"rollback_to":version})
