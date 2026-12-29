import sys; sys.path.insert(0,".")
import pytest, monitor as m

@pytest.fixture(scope="module")
def world():
    data, labels = m.make_fixtures(7)
    return m.train(data["train"],data["reference"],"v1"), data, labels

def run(world, name, day):
    b,d,l = world; return m.evaluate(b,name,d[name],l[name],day)
def crit(r): return {(a["rule"],a["feature"]) for a in r["alerts"] if a["severity"]=="critical"}

def test_stable_has_no_critical(world): assert not crit(run(world,"w01",8))
def test_shift_detected_on_arrival(world): assert ("feature_drift","amount") in crit(run(world,"w05",5))
def test_missing_names_feature(world): assert ("missing_feature","amount") in crit(run(world,"w08",8))
def test_late_labels_unavailable(world):
    r = run(world,"w12",19)
    assert r["label_coverage"] < .95 and r["performance"]["recall"] is None
def test_unarrived_labels_are_ignored(world):
    b,d,l = world; lab = l["w12"].copy(); lab.loc[lab.arrival_day>19,"is_fraud"] = 1
    assert m.evaluate(b,"w12",d["w12"],lab,19) == run(world,"w12",19)
def test_late_labels_complete_later(world): assert run(world,"w12",42)["performance"]["status"] == "complete"
