"""Objective top-1 catalog evaluation, including abstention."""
import json
from pathlib import Path


def load_dataset(path):
    rows=json.loads(Path(path).read_text())
    if not isinstance(rows,list) or not rows:
        raise ValueError("Expected nonempty evaluation data")
    cases=[]
    for row in rows:
        if not isinstance(row,dict) or set(row)!={"query","expected_sku"}:
            raise ValueError("Expected query and expected_sku")
        q,sku=row["query"],row["expected_sku"]
        if not isinstance(q,str) or not q.strip() or (sku is not None and not isinstance(sku,str)):
            raise ValueError("Invalid case")
        cases.append((q,sku))
    return cases


def evaluate(retriever,policy,cases):
    if not cases:
        raise ValueError("Evaluation cases required")
    known={p["sku"] for p in retriever.items}
    rows=[]
    for query,expected in cases:
        if expected is not None and expected not in known:
            raise ValueError("Unknown SKU: "+expected)
        products=retriever.search(query,k=1,policy=policy)
        actual=products[0]["sku"] if products else None
        rows.append({"query":query,"expected":expected,"actual":actual,"correct":actual==expected})
    return {"accuracy":sum(r["correct"] for r in rows)/len(rows),"rows":rows}


def no_regression(before,after):
    return len(before["rows"])==len(after["rows"]) and all(
        not a["correct"] or b["correct"] for a,b in zip(before["rows"],after["rows"]))
