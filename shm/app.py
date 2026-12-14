# -*- coding: utf-8 -*-
"""SHM-DT user interface.  Run:  streamlit run shm/app.py"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
try:
    import streamlit as st
    _IN_STREAMLIT = st.runtime.exists()
except Exception:
    _IN_STREAMLIT = False
if not _IN_STREAMLIT:
    raise SystemExit(
        "Do NOT run this file with Spyder Run / %runfile / python app.py.\n"
        "Instead open Anaconda Prompt / terminal and run:\n"
        '  cd /d "C:\\Users\\zsamadib\\Desktop\\CEIE620 - Intelligent systems\\project"\n'
        "  streamlit run shm/app.py")
import joblib
import sensor_module as sm, image_module as im, shm_dt, fusion as fuz

st.set_page_config(page_title="SHM-DT", layout="wide")
st.title("SHM digital twin – evidence fusion")
tab_s, tab_i, tab_f = st.tabs(["1 Sensor evidence", "2 Image evidence", "3 Fusion & decision"])

with tab_s:
    up = st.file_uploader("Accelerometer CSV (ch0..ch15, optional 'label')", type="csv")
    c1, c2, c3 = st.columns(3)
    sm.FS = c1.number_input("Sampling rate (Hz)", 1.0, 10000.0, sm.FS)
    model = c2.selectbox("Model", list(sm.MODELS), 0)
    uq = c3.selectbox("UQ method", sm.UQ_METHODS, 1)
    holdout = st.checkbox("Only unseen (hold-out) part if labelled", True)
    if st.button("Predict states"):
        src = sm.DATA / "accel_combined.csv"
        if up is not None:
            src = Path(tempfile.gettempdir()) / "uploaded_accel.csv"; src.write_bytes(up.getvalue())
        with st.spinner("Checking/training model..."):
            sm.ensure_model(model, sm.DATA / "accel_combined.csv")
        out = sm.predict(src, holdout_only=holdout, uq_method=uq)
        st.success(f"{len(out)} records saved to data/sensor_predictions.csv "
                   f"(model={model}, uq={uq})")
    if shm_dt.SENSOR_CSV.exists():
        d = pd.read_csv(shm_dt.SENSOR_CSV); st.dataframe(d, width="stretch")
        st.bar_chart(d.set_index("record_id")[["reliability", "uncertainty"]])

with tab_i:
    files = st.file_uploader("Images", type=["jpg", "jpeg", "png", "bmp", "tif"], accept_multiple_files=True)
    c1, c2 = st.columns(2)
    detector = c1.selectbox("Damage estimator", im.DETECTORS, 0)
    comp = c2.text_input("Component these images inspect", "Braced_Frame")
    if st.button("Analyse images"):
        for f in files: (im.DATA / "images" / f.name).write_bytes(f.getvalue())
        im.run(default_component=comp, detector=detector); st.success("Saved data/image_assessments.csv")
    if shm_dt.IMAGE_CSV.exists():
        d = pd.read_csv(shm_dt.IMAGE_CSV); st.dataframe(d, width="stretch")
        for _, r in d.iterrows():
            st.image(str(im.DATA / "images" / r.file), width=240,
                     caption=f"{r.file} [{r.detector}]: damage={r.damage_score}, rel={r.reliability}, blurry={r.is_blurry}")

with tab_f:
    if not (shm_dt.SENSOR_CSV.exists() or shm_dt.IMAGE_CSV.exists()):
        st.info("Create sensor and/or image evidence first.")
    else:
        sids = iids = None
        if shm_dt.SENSOR_CSV.exists():
            sd = pd.read_csv(shm_dt.SENSOR_CSV)
            sids = st.multiselect("Sensor records", sd.record_id.tolist(), sd.record_id.tolist()[-1:])
        if shm_dt.IMAGE_CSV.exists():
            idf = pd.read_csv(shm_dt.IMAGE_CSV)
            iids = st.multiselect("Image records", idf.record_id.tolist(), idf.record_id.tolist())
        c1, c2, c3 = st.columns(3)
        fusion = c1.selectbox("Fusion method", fuz.FUSION_METHODS, 0)
        shm_dt.RELIABILITY_THRESHOLD = c2.slider("Reliability threshold", 0.0, 1.0, shm_dt.RELIABILITY_THRESHOLD)
        shm_dt.UNCERTAINTY_THRESHOLD = c3.slider("Uncertainty threshold", 0.0, 1.0, shm_dt.UNCERTAINTY_THRESHOLD)
        c4, c5 = st.columns(2)
        import datetime as _dt
        today = _dt.date.today()
        win = c4.date_input("Evidence time window",
                            (today - _dt.timedelta(days=30), today))
        age = c5.slider("Stale if older than (days)", 0, 365, 30)
        if st.button("Run inference"):
            t0 = pd.Timestamp(win[0])
            t1 = pd.Timestamp(win[-1]) + pd.Timedelta(days=1)   # inclusive end day
            g, res = shm_dt.run(sids, iids, quiet=True, fusion_method=fusion,
                                t_start=t0, t_end=t1, age_days=age)
            df = pd.DataFrame(res); df["state"] = df.worst_rank.map(shm_dt.RANK_NAME)
            cols = ["component", "state", "fused_rank", "reliability", "uncertainty",
                    "conflict", "critical", "recommendation", "reason", "sources",
                    "fusion_method"]
            if res and res[0].get("stale_sources"):
                cols += ["stale_sources"]
            if fusion == "dempster_shafer":
                cols += ["belief", "conflict_mass"]
            st.dataframe(df[cols], width="stretch")
            w = max(res, key=lambda x: x["worst_rank"])
            st.metric("Overall state", shm_dt.RANK_NAME[w["worst_rank"]], w["recommendation"])
            st.download_button("Download enriched graph (TTL)", g.serialize(format="turtle"), "shm-dt_inferred.ttl")
