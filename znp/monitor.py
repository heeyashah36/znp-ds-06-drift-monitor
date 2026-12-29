"""ZNP-DS-06: fraud-model drift monitoring on SYNTHETIC data."""
import json, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).parent
FIX, ART, REP = ROOT/"fixtures", ROOT/"artifacts", ROOT/"reports"
FEATURES = ["amount", "channel", "hour", "account_age_days"]   # channel: 0 web, 1 app, 2 POS
T = dict(psi_warn=0.10, psi_crit=0.25, miss_warn=0.02, miss_crit=0.10, volume=0.30,
         recall_drop=0.15, precision_drop=0.15, label_coverage=0.95, z_min=2.58)
# (name, rows, scenario)
WINDOWS = [("w01",2500,"stable"),("w02",2500,"stable"),("w03",4000,"seasonal_volume"),("w04",2500,"stable"),
           ("w05",2500,"feature_shift"),("w06",2500,"feature_shift"),("w07",2500,"stable"),
           ("w08",2500,"missing"),("w09",2500,"missing"),("w10",2500,"stable"),
           ("w11",2500,"label_degradation"),("w12",1000,"late_labels")]
EXPECTED = {"feature_shift":"feature_drift", "missing":"missing_feature", "label_degradation":"performance_drop"}

def generate(rng, n, scenario):
    amount = rng.lognormal(4, 1, n)
    channel = rng.choice(3, n, p=[.4,.4,.2])
    if scenario == "feature_shift":
        amount *= 2.5; channel = rng.choice(3, n, p=[.15,.75,.10])
    df = pd.DataFrame(dict(amount=amount.round(2), channel=channel.astype(float),
                           hour=rng.integers(0,24,n).astype(float), account_age_days=rng.gamma(2,200,n).round()))
    z = -6 + 1.6*(np.log(df.amount)-4) + 2.2*(df.hour < 6) - .004*df.account_age_days + 1.2*(df.channel == 0)
    if scenario == "label_degradation":   # same inputs, fraudsters change behaviour
        z = -4.2 - 1.2*(np.log(df.amount)-4) + 1.5*(df.channel == 2)
    df["is_fraud"] = rng.binomial(1, 1/(1+np.exp(-z)))
    miss = .15 if scenario == "missing" else .002
    df.loc[rng.random(n) < miss, "amount"] = np.nan
    return df

def make_fixtures(seed=42):
    rng = np.random.default_rng(seed)
    data = {"train": generate(rng,15000,"stable"), "reference": generate(rng,5000,"stable")}
    labels = {}
    for day,(name,n,sc) in enumerate(WINDOWS, 1):
        d = generate(rng,n,sc); d.insert(0,"txn_id",[f"{name}-{i}" for i in range(n)])
        arrival = np.full(n, day+7)
        if sc == "late_labels": arrival[rng.random(n) < .40] = day+30
        labels[name] = pd.DataFrame(dict(txn_id=d.txn_id, is_fraud=d.pop("is_fraud"), arrival_day=arrival))
        data[name] = d
    return data, labels

def psi(base_share, cur_share):
    b, c = np.clip(base_share,1e-4,None), np.clip(cur_share,1e-4,None)
    return float(np.sum((c-b)*np.log(c/b)))

def shares(x, edges):
    x = x[~np.isnan(x)]
    return np.bincount(np.searchsorted(edges,x,side="right"), minlength=len(edges)+1)/max(len(x),1)

def perf(y, score, thr):
    pred = score >= thr
    return dict(precision=float(precision_score(y,pred,zero_division=0)), recall=float(recall_score(y,pred,zero_division=0)),
                auc=float(roc_auc_score(y,score)) if len(set(y))>1 else None)

def train(tr, ref, version):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
    X = lambda d: d[FEATURES].assign(amount=np.log1p(d.amount))
    model.fit(X(tr), tr.is_fraud)
    score = model.predict_proba(X(ref))[:,1]
    thr = float(np.quantile(score,.97))   # review queue = top 3%
    feats = {}
    for f in FEATURES + ["score"]:
        v = score if f=="score" else ref[f].to_numpy(float)
        ok = v[~np.isnan(v)]
        edges = [0.5,1.5] if f=="channel" else np.unique(np.quantile(ok,np.arange(.1,1,.1))).tolist()
        feats[f] = dict(edges=edges, shares=shares(v,edges).tolist(), min=float(ok.min()), max=float(ok.max()),
                        missing=float(np.isnan(v).mean()))
    return dict(model=model, info=dict(model_version=version, data_version=hashlib.sha256(tr.to_csv(index=False).encode()).hexdigest()[:12],
        n_train=len(tr), n_reference=len(ref), volume=2500, threshold=thr, features=feats,
        score_percentiles={f"p{p}":float(np.percentile(score,p)) for p in (50,90,99)}, performance=perf(ref.is_fraud,score,thr),
        counts=dict(recall=int(ref.is_fraud.sum()), precision=int((score>=thr).sum()))))

def score_of(bundle, d):
    return bundle["model"].predict_proba(d[FEATURES].assign(amount=np.log1p(d.amount)))[:,1]

def evaluate(bundle, name, d, lab, as_of):
    b = bundle["info"]; score = score_of(bundle,d)
    alerts, stats = [], {}
    def alert(rule, sev, feature, reason):
        alerts.append(dict(id=f"{b['model_version']}:{name}:{rule}:{feature}", window=name, rule=rule, severity=sev,
                           feature=feature, reason=reason, model_version=b["model_version"], as_of_day=as_of))
    for f,base in b["features"].items():
        v = score if f=="score" else d[f].to_numpy(float)
        miss = float(np.isnan(v).mean())
        p = psi(base["shares"], shares(v,base["edges"])) if miss < 1 else None
        ok = v[~np.isnan(v)]
        stats[f] = dict(psi=p, missing=miss, out_of_range=float(((ok<base["min"])|(ok>base["max"])).mean()) if len(ok) else None)
        delta = miss-base["missing"]
        if delta >= T["miss_warn"]:
            alert("missing_feature","critical" if delta>=T["miss_crit"] else "warning",f,
                  f"{f} missing {miss:.1%} vs baseline {base['missing']:.1%}")
        if p is None or p >= T["psi_warn"]:
            alert("feature_drift" if f!="score" else "score_drift","critical" if p is None or p>=T["psi_crit"] else "warning",f,
                  f"{f} PSI {p:.3f} (warn {T['psi_warn']}, critical {T['psi_crit']})" if p is not None else f"{f} entirely missing")
    change = len(d)/b["volume"]-1
    if abs(change) >= T["volume"]:
        alert("volume_change","info","row_count",f"{len(d)} rows, {change:+.0%} vs expected {b['volume']}")
    # Labels that have not arrived are dropped from the join: they are unknown, never 0.
    known = d[["txn_id"]].assign(score=score).merge(lab[lab.arrival_day <= as_of][["txn_id","is_fraud"]], on="txn_id")
    coverage = len(known)/len(d)
    result = dict(status="unavailable", precision=None, recall=None, auc=None)
    if coverage >= T["label_coverage"]:
        result = dict(status="complete", **perf(known.is_fraud,known.score,b["threshold"]))
        for m in ("recall","precision"):
            drop = b["performance"][m]-result[m]
            n1 = b["counts"][m]
            n2 = int(known.is_fraud.sum()) if m=="recall" else int((known.score>=b["threshold"]).sum())
            pool = (b["performance"][m]*n1 + result[m]*n2)/max(n1+n2,1)
            se = np.sqrt(pool*(1-pool)*(1/n1+1/max(n2,1)))
            if drop >= T[f"{m}_drop"] and se > 0 and drop/se >= T["z_min"]:
                alert("performance_drop","critical",m,f"{m} {result[m]:.2f} vs baseline {b['performance'][m]:.2f}")
    return dict(window=name, as_of_day=as_of, n=len(d), label_coverage=coverage, performance=result, features=stats,
                score_percentiles={f"p{p}":float(np.percentile(score,p)) for p in (50,90,99)}, alerts=alerts)

def run_all(bundle, data, labels):
    # each window is judged twice: on arrival (inputs only) and after the 7-day label delay
    return [dict(on_arrival=evaluate(bundle,n,data[n],labels[n],day), matured=evaluate(bundle,n,data[n],labels[n],day+7))
            for day,(n,_,_) in enumerate(WINDOWS,1)]

def accuracy(results):
    tp=fp=fn=tn=0; delays={}
    for (name,_,sc),r in zip(WINDOWS,results):
        fired = {a["rule"] for a in r["matured"]["alerts"] if a["severity"]!="info"}
        want = EXPECTED.get(sc)
        if want:
            hit = want in fired; tp+=hit; fn+=not hit
            early = want in {a["rule"] for a in r["on_arrival"]["alerts"]}
            if hit: delays[name] = 0 if early else 7
        elif fired: fp+=1
        else: tn+=1
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,delay_days=delays)

def build(seed=42):
    data, labels = make_fixtures(seed)
    for p in (FIX,ART,REP): p.mkdir(exist_ok=True)
    for n,d in data.items(): d.to_csv(FIX/f"{n}.csv",index=False)
    for n,d in labels.items(): d.to_csv(FIX/f"{n}_labels.csv",index=False)
    bundle = train(data["train"],data["reference"],"v1")
    joblib.dump(bundle,ART/"v1.joblib"); (ART/"active.txt").write_text("v1")
    results = run_all(bundle,data,labels); info = bundle["info"]
    (REP/"results.json").write_text(json.dumps(results,indent=1))
    (ART/"baseline_v1.json").write_text(json.dumps(info,indent=1))
    totals = dict(tp=0,fp=0,fn=0,tn=0)
    for s in range(200,220):   # repeat on 20 unseen seeds
        d,l = make_fixtures(s); a = accuracy(run_all(train(d["train"],d["reference"],"v1"),d,l))
        for k in totals: totals[k]+=a[k]
    one = accuracy(results)
    lines = ["# Alerts report (synthetic data)", "", f"Model v1, data {info['data_version']}. Thresholds: `{T}`", "",
             "Performance alerts need an absolute drop AND a two-proportion z of at least z_min. z_min was added after a first run (seeds 100-119) gave 14 false alerts in 140 non-fault windows (10.0%) with 100/100 detected. The repeat figures below use different seeds.", "", "## Seed 42 fixtures", "", "| Window | Scenario | Labels on arrival+7d | Recall | Alerts (severity, rule, feature) |", "|---|---|---|---|---|"]
    for (n,_,sc),r in zip(WINDOWS,results):
        m=r["matured"]; rec=m["performance"]["recall"]
        al="; ".join(f"{a['severity']} {a['rule']} {a['feature']}" for a in m["alerts"]) or "none"
        lines.append(f"| {n} | {sc} | {m['label_coverage']:.0%} | {'unavailable' if rec is None else f'{rec:.2f}'} | {al} |")
    lines += ["", f"Window-level result, seed 42: {one}", "", f"20 other seeds: {totals}",
              f"False alert rate {totals['fp']/(totals['fp']+totals['tn']):.1%}, detection rate {totals['tp']/(totals['tp']+totals['fn']):.1%}.",
              "", "Delay is in days after the window arrives: input rules fire at 0, performance rules wait for labels (7)."]
    (REP/"alerts_report.md").write_text("\n".join(lines))
    perf_txt = ", ".join(f"{k} {v:.3f}" for k,v in info["performance"].items())
    (ROOT/"MODEL_CARD.md").write_text(f"""# Model card: fraud baseline v1
**Type:** logistic regression (median imputation, scaling, log amount). Review threshold {info['threshold']:.4f} (top 3% of reference scores).
**Data:** custom SYNTHETIC transactions, generator seed {seed}, data version {info['data_version']}. {info['n_train']} train, {info['n_reference']} reference. 50,000 rows in total with 30,000 monitoring rows. Amounts are unitless mock values. PaySim was not used.
**Features:** {', '.join(FEATURES)}.
**Reference performance:** {perf_txt}. Score percentiles {info['score_percentiles']}.
**Intended use:** demonstrating drift monitoring and analyst review.
**Not for:** real transaction decisions.
**Limits:** simple invented fraud patterns; shifts are large and clean; performance on small windows is noisy; no fairness analysis; late-label windows have no performance figures until 95% coverage.
""")
    print("\n".join(lines))

if __name__ == "__main__":
    build()
