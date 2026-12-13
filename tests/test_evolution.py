import pytest
from app.agents.evaluator import load_dataset
from app.agents.evolution import RecursiveEvolutionEngine
from app.agents.ranking_policy import PolicyStore,validate_policy
from app.rag.catalog import CatalogRetriever
from train_agent import DATA


def splits():
    return [load_dataset(DATA/(name+".json")) for name in ("training","validation","holdout")]


def test_evolution_promotion_reload_and_rollback(tmp_path):
    store=PolicyStore(tmp_path/"policy.json")
    r=CatalogRetriever(store=store)
    assert r.search("cheap ANC")[0]["sku"]=="AX-100"
    engine=RecursiveEvolutionEngine(r)
    dry=engine.evolve(*splits())
    assert dry["training"]>dry["baseline"]["training"]
    assert dry["holdout_passed"] and not dry["promoted"]
    assert not store.path.exists()
    result=engine.evolve(*splits(),promote=True)
    assert result["promoted"] and store.load()["version"]==1
    assert r.search("cheap ANC")[0]["sku"]=="AX-200"
    assert r.search("headphones")[0]["sku"]=="AX-100"
    assert r.search("espresso machine")==[]
    assert not engine.evolve(*splits(),promote=True)["promoted"]
    store.rollback(0)
    assert store.load()["version"]==2
    assert r.search("cheap ANC")[0]["sku"]=="AX-100"


@pytest.mark.parametrize("policy",[
    {"budget_weight":-1},{"budget_weight":3},{"budget_weight":float("nan")},
    {"budget_weight":True},{"budget_weight":1,"code":"x"},{"budget_weight":"1"},
])
def test_invalid_policy(policy):
    with pytest.raises(ValueError):
        validate_policy(policy)


def test_holdout_regression_rejected(tmp_path):
    store=PolicyStore(tmp_path/"policy.json")
    engine=RecursiveEvolutionEngine(CatalogRetriever(store=store))
    train,valid,_=splits()
    result=engine.evolve(train,valid,[("budget ANC","AX-100")],promote=True)
    assert not result["holdout_passed"] and not result["promoted"]
    assert not store.path.exists()


def test_split_overlap_rejected(tmp_path):
    engine=RecursiveEvolutionEngine(CatalogRetriever(store=PolicyStore(tmp_path/"p.json")))
    train,valid,test=splits()
    with pytest.raises(ValueError):
        engine.evolve(train,valid+[train[0]],test)


def test_invalid_proposal_ignored(tmp_path):
    def invalid(policy,failures):
        yield {"budget_weight":9}
    store=PolicyStore(tmp_path/"policy.json")
    result=RecursiveEvolutionEngine(CatalogRetriever(store=store),invalid).evolve(*splits(),promote=True)
    assert not result["promoted"] and not store.path.exists()
