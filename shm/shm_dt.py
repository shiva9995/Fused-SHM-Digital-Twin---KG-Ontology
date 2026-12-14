# -*- coding: utf-8 -*-
"""
SHM-DT: load ontology (Turtle) -> read twin outputs from CSV (sensor + image)
-> add them as instances -> apply the ontology's rules -> fuse evidence with a
SELECTABLE fusion method (weighted_mean | worst_case | dempster_shafer)
-> structure condition + recommendation.
Supports time-window selection (t_start/t_end) and evidence staleness (age_days).
Dependencies: rdflib, pandas (+ sensor_module / image_module / fusion).
"""
from pathlib import Path
import argparse, os, sys, datetime
import pandas as pd
from rdflib import Graph, Namespace, Literal, RDF, RDFS, XSD
from rdflib.namespace import PROV, OWL

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fusion as FZ

# ----------------------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------------------
DATA = HERE.parent / "data"
TTL_PATH = Path(os.environ.get("SHM_TTL", r"C:\Users\zsamadib\Desktop\Protege-5.6.7\shm-dt.ttl"))
if not TTL_PATH.exists() and (DATA / "shm-dt.ttl").exists():
    TTL_PATH = DATA / "shm-dt.ttl"
OUT_PATH = TTL_PATH.with_name("shm-dt_inferred.ttl")      # original is never overwritten
SENSOR_CSV = DATA / "sensor_predictions.csv"
IMAGE_CSV = DATA / "image_assessments.csv"
SHM = Namespace("http://www.semanticweb.org/zsamadib/shm-dt#")

RELIABILITY_THRESHOLD = 0.5     # LowReliabilityEvidence
UNCERTAINTY_THRESHOLD = 0.6     # HighUncertaintyEvidence
CONFLICT_RANK_GAP = 2           # sources disagree if ranks differ by >= this
CONCERNING_RANK = 3             # rank >= 3 means "moderate or worse"
AGE_DAYS = 30.0                 # evidence older than this is stale (StaleEvidence)

NAMES = {
    "Component": "Component", "Structure": "Structure",
    "ConditionAssessment": "ConditionAssessment",
    "EvidenceReport": "EvidenceReport", "EvidenceReliability": "EvidenceReliability",
    "ConditionState": "ConditionState", "Recommendation": "Recommendation",
    "ConcerningAssessment": "ConcerningAssessment",
    "LowReliabilityEvidence": "LowReliabilityEvidence",
    "CriticalComponent": "CriticalComponent",
    "hasConditionState": "hasConditionState",
    "hasEvidenceReliability": "hasEvidenceReliability",
    "isSupportedByEvidence": "isSupportedByEvidence",
    "assessesComponent": "assessesComponent",
    "hasCriticalityLevel": "hasCriticalityLevel",
    "isPartOf": "isPartOf",
    "hasOrdinalRank": "hasOrdinalRank",
    "hasReliabilityScore": "hasReliabilityScore",
}
# NEW terms created by this script if missing (declared as OWL entities)
NEW_TERMS = {
    "hasUncertaintyScore": "hasUncertaintyScore", "hasDamageScore": "hasDamageScore",
    "HighUncertaintyEvidence": "HighUncertaintyEvidence", "sourceType": "sourceType",
    # method/provenance extensions
    "hasModelName": "hasModelName",               # sensor model used
    "hasUQMethod": "hasUQMethod",                 # uncertainty-quantification method
    "hasDamageEstimationMethod": "hasDamageEstimationMethod",   # image detector
    "hasFusionMethod": "hasFusionMethod",         # fusion rule used
    "hasFusedRank": "hasFusedRank",               # fused ordinal rank (float)
    "hasConflictMass": "hasConflictMass",         # Dempster-Shafer conflict K
    "hasBeliefScore": "hasBeliefScore",           # DS belief in "Concerning"
    # time/staleness extensions
    "hasTimestamp": "hasTimestamp",               # xsd:dateTime on EvidenceReport
    "hasEvidenceAgeDays": "hasEvidenceAgeDays",   # float age at fusion time
    "StaleEvidence": "StaleEvidence",             # inferred class (age > threshold)
}
CRITICAL_LEVELS = {"High", "Critical", "HighCriticality", "Critical_Level"}
STATE_RANK = {"Good": 1, "Fair": 2, "Moderate": 3, "Poor": 4, "Severe": 5}
RANK_NAME = {v: k for k, v in STATE_RANK.items()}

# ----------------------------------------------------------------------
# 2. INPUT DATA: read from the CSV files written by the two modules
# ----------------------------------------------------------------------
def _sid(x):
    return "".join(c if c.isalnum() or c == "_" else "_" for c in str(x))

def _in_window(ts, t_start, t_end):
    """None bounds = no filtering; records without timestamp are dropped when
    a window is set (they cannot be verified)."""
    if t_start is None and t_end is None:
        return True
    if not ts:
        return False
    t = pd.Timestamp(ts)
    if t_start is not None and t < t_start: return False
    if t_end is not None and t > t_end: return False
    return True

def records_from_sensor_csv(path=SENSOR_CSV, record_ids=None, t_start=None, t_end=None):
    """Each sensor record -> one assessment per braced component."""
    from sensor_module import STATE_TO_COMPONENT_STATE
    df = pd.read_csv(path)
    if record_ids is not None: df = df[df.record_id.isin(record_ids)]
    recs = []
    for _, r in df.iterrows():
        if not _in_window(r.get("timestamp", ""), t_start, t_end): continue
        for comp, st in STATE_TO_COMPONENT_STATE[int(r.pred_state)].items():
            i = _sid(r.record_id)
            recs.append(dict(assessment=f"CA_{comp}_{i}", assessment_class="ForecastAssessment",
                             component=comp, state=st, report=f"SensorReport_{i}",
                             reliability=f"Rel_{i}_{comp}", score=float(r.reliability),
                             uncertainty=float(r.uncertainty), agent_run=f"Run_{i}",
                             source="sensor", damage_score=None,
                             model_name=str(r.get("model_name", "")),
                             uq_method=str(r.get("uq_method", "")), detector="",
                             timestamp=str(r.get("timestamp", ""))))
    return recs

def records_from_image_csv(path=IMAGE_CSV, record_ids=None, t_start=None, t_end=None):
    df = pd.read_csv(path)
    if record_ids is not None: df = df[df.record_id.isin(record_ids)]
    recs = []
    for _, r in df.iterrows():
        if not _in_window(r.get("timestamp", ""), t_start, t_end): continue
        i = _sid(r.record_id)
        recs.append(dict(assessment=f"CA_{i}", assessment_class="DefectAssessment",
                         component=r.component, state=r.pred_state, report=f"ImgReport_{i}",
                         reliability=f"Rel_{i}", score=float(r.reliability),
                         uncertainty=float(r.uncertainty), agent_run=f"Run_{i}",
                         source="image", damage_score=float(r.damage_score),
                         model_name="", uq_method="",
                         detector=str(r.get("detector", "blackhat_otsu")),
                         timestamp=str(r.get("timestamp", ""))))
    return recs

# ----------------------------------------------------------------------
# 3. LOAD ONTOLOGY + STARTUP CHECK
# ----------------------------------------------------------------------
def iri(key):
    return SHM[NAMES[key]] if key in NAMES else SHM[NEW_TERMS[key]]

def load_graph(quiet=False):
    g = Graph()
    g.parse(TTL_PATH, format="turtle")
    g.bind("shm", SHM); g.bind("prov", PROV)
    if not quiet: print(f"Loaded {len(g)} triples from {TTL_PATH.name}")
    missing = [n for n in NAMES.values() if (SHM[n], None, None) not in g]
    if missing and not quiet:
        print("WARNING - not found in ontology (check spelling in NAMES):", missing)
    dt = {k: OWL.DatatypeProperty for k in
          ("hasUncertaintyScore", "hasDamageScore", "sourceType",
           "hasModelName", "hasUQMethod", "hasDamageEstimationMethod",
           "hasFusionMethod", "hasFusedRank", "hasConflictMass", "hasBeliefScore",
           "hasTimestamp", "hasEvidenceAgeDays")}
    for k, cls in (("HighUncertaintyEvidence", OWL.Class), ("StaleEvidence", OWL.Class),
                   *dt.items()):
        if (iri(k), RDF.type, None) not in g: g.add((iri(k), RDF.type, cls))
    return g

# ----------------------------------------------------------------------
# 4. ADD INPUT DATA AS INDIVIDUALS (ABox)
# ----------------------------------------------------------------------
def ensure_states(g):
    for name, rank in STATE_RANK.items():
        s = SHM[name]
        if (s, RDF.type, iri("ConditionState")) in g: continue
        if (SHM["State_" + name], RDF.type, iri("ConditionState")) in g: continue
        g.add((s, RDF.type, iri("ConditionState")))
        g.add((s, iri("hasOrdinalRank"), Literal(rank, datatype=XSD.int)))

def state_node(g, name):
    alt = SHM["State_" + name]
    return alt if (alt, RDF.type, iri("ConditionState")) in g else SHM[name]

def add_records(g, records):
    ensure_states(g)
    now = datetime.datetime.now()
    for r in records:
        a, rep, rel = SHM[r["assessment"]], SHM[r["report"]], SHM[r["reliability"]]
        comp, run = SHM[r["component"]], SHM[r["agent_run"]]
        g.add((comp, RDF.type, iri("Component")))
        g.add((rel, RDF.type, iri("EvidenceReliability")))
        g.add((rel, iri("hasReliabilityScore"), Literal(r["score"], datatype=XSD.float)))
        g.add((rel, iri("hasUncertaintyScore"), Literal(r["uncertainty"], datatype=XSD.float)))
        if r.get("uq_method"):
            g.add((rel, iri("hasUQMethod"), Literal(r["uq_method"])))
        g.add((rep, RDF.type, iri("EvidenceReport")))
        g.add((rep, PROV.wasGeneratedBy, run))
        g.add((rep, iri("sourceType"), Literal(r["source"])))
        if r.get("model_name"):
            g.add((rep, iri("hasModelName"), Literal(r["model_name"])))
        if r.get("detector"):
            g.add((rep, iri("hasDamageEstimationMethod"), Literal(r["detector"])))
        if r.get("timestamp"):
            ts = pd.Timestamp(r["timestamp"]).to_pydatetime()
            g.add((rep, iri("hasTimestamp"), Literal(ts)))
            age = (now - ts).total_seconds() / 86400.0
            g.add((rel, iri("hasEvidenceAgeDays"), Literal(float(max(age, 0.0)), datatype=XSD.float)))
        g.add((rep, iri("hasEvidenceReliability"), rel))
        if r.get("damage_score") is not None:
            g.add((rep, iri("hasDamageScore"), Literal(r["damage_score"], datatype=XSD.float)))
        g.add((a, RDF.type, SHM[r["assessment_class"]]))
        g.add((a, iri("assessesComponent"), comp))
        g.add((a, iri("hasConditionState"), state_node(g, r["state"])))
        g.add((a, iri("isSupportedByEvidence"), rep))
    return g

# ----------------------------------------------------------------------
# 5. REASONING: the ontology's defined classes, as SPARQL rules
# ----------------------------------------------------------------------
def run_rules(g):
    prefixes = f"""PREFIX shm: <{SHM}> PREFIX rdfs: <{RDFS}> PREFIX prov: <{PROV}>
                   PREFIX xsd: <{XSD}> PREFIX rdf: <{RDF}> """
    n = NAMES
    g.update(prefixes + f"""
      INSERT {{ ?a a shm:{n['ConcerningAssessment']} }}
      WHERE  {{ ?a shm:{n['hasConditionState']} ?s .
               ?s shm:{n['hasOrdinalRank']} ?r . FILTER(?r >= {CONCERNING_RANK}) }}""")
    g.update(prefixes + f"""
      INSERT {{ ?rel a shm:{n['LowReliabilityEvidence']} }}
      WHERE  {{ ?rel a shm:{n['EvidenceReliability']} ;
                     shm:{n['hasReliabilityScore']} ?x .
               FILTER(?x < {RELIABILITY_THRESHOLD}) }}""")
    g.update(prefixes + f"""
      INSERT {{ ?rel a shm:HighUncertaintyEvidence }}
      WHERE  {{ ?rel shm:hasUncertaintyScore ?u . FILTER(?u > {UNCERTAINTY_THRESHOLD}) }}""")
    g.update(prefixes + f"""
      INSERT {{ ?rel a shm:StaleEvidence }}
      WHERE  {{ ?rel shm:hasEvidenceAgeDays ?a .
               FILTER(?a > {AGE_DAYS}) }}""")
    levels = ", ".join(f"shm:{l}" for l in CRITICAL_LEVELS)
    g.update(prefixes + f"""
      INSERT {{ ?c a shm:{n['CriticalComponent']} }}
      WHERE  {{ ?c shm:{n['hasCriticalityLevel']} ?l . FILTER(?l IN ({levels})) }}""")
    return g

# ----------------------------------------------------------------------
# 6. FUSION: per component, per source -> fused condition + recommendation
# ----------------------------------------------------------------------
def fuse(g, fusion_method="weighted_mean", age_days=AGE_DAYS):
    q = f"""PREFIX shm: <{SHM}>
    SELECT ?comp ?rank ?rel ?unc ?src ?age WHERE {{
      ?a shm:{NAMES['assessesComponent']} ?comp ;
         shm:{NAMES['hasConditionState']}/shm:{NAMES['hasOrdinalRank']} ?rank ;
         shm:{NAMES['isSupportedByEvidence']} ?rep .
      ?rep shm:sourceType ?src ; shm:{NAMES['hasEvidenceReliability']} ?r .
      ?r shm:{NAMES['hasReliabilityScore']} ?rel ; shm:hasUncertaintyScore ?unc .
      OPTIONAL {{ ?r shm:hasEvidenceAgeDays ?age }}
    }}"""
    per = {}
    for comp, rank, rel, unc, src, age in g.query(q):
        per.setdefault(comp, {}).setdefault(str(src), []).append(
            (int(rank), float(rel), float(unc),
             float(age) if age is not None else None))

    results = []
    for comp, srcs in per.items():
        name = str(comp).split("#")[-1]
        summ = {}
        for s, items in srcs.items():
            agg = FZ.aggregate([(k, r, u) for k, r, u, _ in items])
            ages = [a for _, _, _, a in items if a is not None]
            agg["mean_age_days"] = round(sum(ages) / len(ages), 2) if ages else None
            agg["stale"] = bool(ages) and (sum(ages) / len(ages) > age_days)
            summ[s] = agg
        f = FZ.fuse(fusion_method, summ, RELIABILITY_THRESHOLD)
        critical = (comp, RDF.type, iri("CriticalComponent")) in g
        rec, why = FZ.decide(f, RELIABILITY_THRESHOLD, UNCERTAINTY_THRESHOLD, critical)
        results.append(dict(component=name, worst_rank=f["worst"], fused_rank=f["fused_rank"],
                            reliability=round(f["reliability"], 3), uncertainty=round(f["uncertainty"], 3),
                            critical=critical, conflict=f["conflict"], recommendation=rec, reason=why,
                            fusion_method=fusion_method, belief=f["belief"], conflict_mass=f["conflict_mass"],
                            source_gap=f["gap"], usable=f["usable"],
                            stale_sources=f["stale_sources"], all_stale=f["all_stale"],
                            sources={s: {k: round(v, 3) for k, v in d.items() if isinstance(v, (int, float))}
                                     for s, d in summ.items()}))
        rec_node = SHM[f"Rec_{name}_auto"]
        g.add((rec_node, RDF.type, SHM[rec]))
        g.add((rec_node, RDF.type, iri("Recommendation")))
        g.add((rec_node, iri("hasFusionMethod"), Literal(fusion_method)))
        g.add((rec_node, iri("hasFusedRank"), Literal(float(f["fused_rank"]), datatype=XSD.float)))
        if f["conflict_mass"] is not None:
            g.add((rec_node, iri("hasConflictMass"), Literal(float(f["conflict_mass"]), datatype=XSD.float)))
        if f["belief"] is not None:
            g.add((rec_node, iri("hasBeliefScore"), Literal(float(f["belief"]), datatype=XSD.float)))
    return results

# ----------------------------------------------------------------------
# 7. REPORTING
# ----------------------------------------------------------------------
def report(g, results):
    def members(cls):
        return sorted(str(s).split("#")[-1] for s in g.subjects(RDF.type, iri(cls)))
    print("\n=== Inferred class counts ===")
    for c in ("CriticalComponent", "LowReliabilityEvidence", "HighUncertaintyEvidence",
              "StaleEvidence", "ConcerningAssessment"):
        print(f"{c:24s}: {len(members(c))}")
    print("\n=== Structure condition ===")
    print(f"{'Component':16s}{'State':10s}{'Reliab.':9s}{'Uncert.':9s}{'Conflict':10s}Recommendation (reason)")
    for r in sorted(results, key=lambda x: -x["worst_rank"]):
        stale = f" stale={','.join(r['stale_sources'])}" if r["stale_sources"] else ""
        print(f"{r['component']:16s}{RANK_NAME.get(r['worst_rank'], '?'):10s}{r['reliability']:<9.2f}"
              f"{r['uncertainty']:<9.2f}{str(r['conflict']):10s}{r['recommendation']} ({r['reason']}){stale}")
    if results:
        w = max(results, key=lambda x: x["worst_rank"])
        print(f"\nOverall structure state: {RANK_NAME.get(w['worst_rank'])} "
              f"(governed by {w['component']}) -> {w['recommendation']}   "
              f"[fusion={w['fusion_method']}]")

def run(sensor_ids=None, image_ids=None, sensor_csv=SENSOR_CSV, image_csv=IMAGE_CSV,
        save=True, quiet=False, fusion_method="weighted_mean",
        t_start=None, t_end=None, age_days=AGE_DAYS):
    """Importable entry point (used by the UI). Returns (graph, results).
    t_start/t_end: pd.Timestamp/ISO strings selecting the evidence time window;
    age_days: staleness threshold (evidence older than this cannot support decisions)."""
    global AGE_DAYS
    if fusion_method not in FZ.FUSION_METHODS:
        raise ValueError(f"fusion_method must be one of {FZ.FUSION_METHODS}")
    AGE_DAYS = float(age_days)
    t_start = pd.Timestamp(t_start) if t_start is not None else None
    t_end = pd.Timestamp(t_end) if t_end is not None else None
    g = load_graph(quiet)
    recs = []
    n0 = n1 = 0
    if sensor_csv and Path(sensor_csv).exists():
        recs += records_from_sensor_csv(sensor_csv, sensor_ids, t_start, t_end)
    if image_csv and Path(image_csv).exists():
        recs += records_from_image_csv(image_csv, image_ids, t_start, t_end)
    if (t_start or t_end) and not quiet:
        print(f"Time window: {t_start} .. {t_end}  ->  {len(recs)} records kept")
    add_records(g, recs)
    run_rules(g)
    results = fuse(g, fusion_method, AGE_DAYS)
    if not quiet: report(g, results)
    if save:
        g.serialize(OUT_PATH, format="turtle")
        if not quiet: print(f"\nSaved enriched graph to {OUT_PATH}")
    return g, results

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor-records", nargs="*", help="record_ids (default: all)")
    ap.add_argument("--image-records", nargs="*", help="record_ids (default: all)")
    ap.add_argument("--all-sensor", action="store_true")
    ap.add_argument("--fusion", default="weighted_mean", choices=FZ.FUSION_METHODS)
    ap.add_argument("--from", dest="t_from", default=None, help="ISO datetime, e.g. 2026-12-13")
    ap.add_argument("--to", dest="t_to", default=None, help="ISO datetime")
    ap.add_argument("--age-days", type=float, default=AGE_DAYS, help="stale if older than this")
    a = ap.parse_args()
    ids = None
    if not a.all_sensor and a.sensor_records is None and SENSOR_CSV.exists():
        ids = [pd.read_csv(SENSOR_CSV).record_id.iloc[-1]]
    run(ids, a.image_records, fusion_method=a.fusion, t_start=a.t_from, t_end=a.t_to,
        age_days=a.age_days)
