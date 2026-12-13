"""Offline evaluation CLI; promotion is opt-in."""
import argparse
import json
from pathlib import Path
from app.agents.evaluator import load_dataset
from app.agents.evolution import RecursiveEvolutionEngine,deterministic_candidates
from app.agents.ranking_policy import PolicyStore
from app.rag.catalog import CatalogRetriever

DATA=Path(__file__).parent/"app/data/evaluation"


def main():
    parser=argparse.ArgumentParser()
    for split in ("training","validation","holdout"):
        parser.add_argument("--"+split,type=Path,default=DATA/(split+".json"))
    parser.add_argument("--policy-path",type=Path)
    parser.add_argument("--iterations",type=int,default=5)
    parser.add_argument("--promote",action="store_true")
    parser.add_argument("--rollback",type=int)
    parser.add_argument("--llm-model",help="Optional model; sends reviewed training failures only")
    args=parser.parse_args()
    store=PolicyStore(args.policy_path)
    if args.rollback is not None:
        if args.promote or args.llm_model:
            parser.error("Rollback cannot be combined with promotion or model proposal")
        print(json.dumps(store.rollback(args.rollback),indent=2))
        return
    proposer=deterministic_candidates
    if args.llm_model:
        from app.agents.llm_proposer import openai_proposer
        proposer=openai_proposer(args.llm_model)
    engine=RecursiveEvolutionEngine(CatalogRetriever(store=store),proposer)
    result=engine.evolve(load_dataset(args.training),load_dataset(args.validation),
                         load_dataset(args.holdout),args.iterations,args.promote)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
