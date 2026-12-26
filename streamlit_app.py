"""LungVision AI research workstation. This UI never imports TensorFlow."""
import base64
import hashlib
import io
import json
import os
import html
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from core.config import ROOT, REPORT_DIR, MAX_BATCH, MAX_BATCH_BYTES, NOTICE, read_metadata, read_json
from core.images import InvalidImage, preview_image, validate_image
from core.client import APIClient, APIError

st.set_page_config(page_title="LungVision AI | Research Workstation",page_icon="🫁",layout="wide",initial_sidebar_state="expanded")
load_dotenv(ROOT/".env")
st.markdown("<style>"+(ROOT/"assets/dashboard.css").read_text(encoding="utf-8")+"</style>",unsafe_allow_html=True)
META=read_metadata()
METRICS=read_json(REPORT_DIR/"test_metrics.json")
FIGURES=REPORT_DIR/"figures"

def setting(name,default=""):
    try:
        return str(st.secrets.get(name,os.getenv(name,default)))
    except Exception:
        return os.getenv(name,default)

client=APIClient(setting("LUNGVISION_API_URL","http://127.0.0.1:8000"),setting("LUNGVISION_API_KEY"))
def hero(title,subtitle):
    st.markdown(f'<div class="lv-hero"><span class="lv-tag">RESEARCH WORKSTATION</span><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',unsafe_allow_html=True)

def report_header(result):
    label=html.escape(result["predicted_dataset_label"])
    conf=float(result["confidence"])
    st.markdown(f'<div class="lv-report"><small>Top predicted dataset label</small><strong>{label}</strong><small>Model score: {conf:.1%} · Not a diagnosis</small></div>',unsafe_allow_html=True)
    if result["review_required"]:
        st.warning("Low model confidence — flagged for review by the demonstration threshold.")
    else:
        st.info("Score meets the demonstration threshold. This does not establish clinical reliability.")
    st.caption("Four mutually exclusive dataset labels; other diseases are outside the model's scope.")
    for name,p in sorted(result["probabilities"].items(),key=lambda item:item[1],reverse=True):
        val=max(0.,min(1.,float(p)))
        cls="lv-fill" if name==result["predicted_dataset_label"] else "lv-fill-alt"
        st.markdown(f'<div class="lv-prob"><div class="lv-prob-top"><span>{html.escape(name)}</span><strong>{val:.1%}</strong></div><div class="lv-track"><div class="{cls}" style="width:{val*100:.3f}%"></div></div></div>',unsafe_allow_html=True)
    a,b=st.columns(2)
    a.metric("Inference",f'{result["latency_ms"]:.0f} ms',help="Backend inference processing time, excluding model initialization and network")
    b.metric("Model version",result["model_version"])
    payload={k:v for k,v in result.items() if k!="gradcam_png_base64"}
    st.download_button("Download JSON research result",json.dumps(payload,indent=2),
        file_name="lungvision_research_result.json",mime="application/json",use_container_width=True)

def error_box(exc):
    st.error(str(exc))
    st.caption("Start the FastAPI backend first or verify LUNGVISION_API_URL and the configured API key.")

def chart(name,caption=None):
    st.image(str(FIGURES/name),use_container_width=True,caption=caption)

with st.sidebar:
    st.markdown('<div class="lv-brand"><div class="lv-mark">LV</div><div><strong>LungVision AI</strong><small>Imaging research</small></div></div>',unsafe_allow_html=True)
    page=st.radio("Workspace",["Image review","Batch review","Model performance","About & safety"],label_visibility="collapsed")
    st.divider()
    st.caption("BACKEND")
    if st.button("Check connection",use_container_width=True):
        try:
            with st.spinner("Connecting…"):
                st.session_state["health"]=client.health()
        except APIError as exc:
            st.session_state["health"]={"error":str(exc)}
    health=st.session_state.get("health")
    if health:
        if "error" in health: st.error("API unavailable")
        else:
            st.success("API connected")
            st.caption("Model ready" if health.get("model_loaded") else "Model loads on first inference")
    else:
        st.caption("Connection not checked.")
    st.caption("DenseNet121 · V1.0.0")
    st.divider()
    if st.button("Clear session results",use_container_width=True):
        # Rotate widget keys as well as deleting derived results.
        for k in ["single_result","single_id","batch_result","batch_id"]:
            st.session_state.pop(k,None)
        st.session_state["upload_revision"]=st.session_state.get("upload_revision",0)+1
        st.rerun()
    st.caption("Research use only · Not a diagnostic device")
    st.caption("Developer: Arif Miah")

revision=st.session_state.get("upload_revision",0)
if page=="Image review":
    hero("Chest X-ray image review","Upload a de-identified research image and inspect the model's four-class output and explanation.")
    left,right=st.columns([1,1.1],gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Input image")
            uploaded=st.file_uploader("Chest X-ray (PNG or JPG)",type=["png","jpg","jpeg"],key=f"single_upload_{revision}")
            data=None; image_id=None
            if uploaded is not None:
                try:
                    data=uploaded.getvalue()
                    details=validate_image(data)
                    image_id=hashlib.sha256(data).hexdigest()
                    st.image(preview_image(data),use_container_width=True)
                    st.caption(f'{details["format"]} · {details["width"]} × {details["height"]} · {len(data)/1024:.1f} KiB')
                except InvalidImage as exc:
                    st.error(str(exc)); data=None; image_id=None
            else:
                st.info("Select an image to start. Only de-identified research images are supported.")
            if st.session_state.get("single_id")!=image_id:
                st.session_state.pop("single_result",None)
                st.session_state["single_id"]=image_id
            consent=st.checkbox("I confirm this image is de-identified and permitted for research use.",key=f"consent_{revision}_{image_id}")
            explain=st.toggle("Generate Grad-CAM heatmap",value=True,help="Highlights image regions influential for the selected model label.")
            if st.button("Analyze image",type="primary",use_container_width=True,disabled=data is None or not consent):
                st.session_state.pop("single_result",None)
                try:
                    with st.spinner("Running model inference…"):
                        st.session_state["single_result"]=client.predict(data,explain)
                        st.session_state["single_id"]=image_id
                except APIError as exc:
                    error_box(exc)
    with right:
        with st.container(border=True):
            st.subheader("Model output")
            result=st.session_state.get("single_result")
            if result:
                report_header(result)
            else:
                st.caption("Prediction results will appear here after an analysis.")
                for label in META["class_names"]:
                    st.markdown(f"**{label}**")
                    st.progress(0)
    result=st.session_state.get("single_result")
    if result and result.get("gradcam_png_base64"):
        with st.container(border=True):
            st.subheader("Visual explanation")
            a,b=st.columns(2)
            if data:
                a.image(preview_image(data),caption="Input image",use_container_width=True)
            heat=base64.b64decode(result["gradcam_png_base64"])
            b.image(heat,caption="Grad-CAM overlay on resized model input",use_container_width=True)
            st.caption("Heatmap indicates influence on the selected model score. It is not a disease localization or validated lesion mask.")
            st.download_button("Download heatmap PNG",heat,file_name="lungvision_gradcam.png",mime="image/png")
    elif result and result.get("explanation_status")=="unavailable":
        st.warning("Grad-CAM could not be generated. Classification output is available.")
elif page=="Batch review":
    hero("Batch image review","Compare research model outputs across up to eight de-identified images.")
    with st.container(border=True):
        uploads=st.file_uploader("PNG or JPEG images",type=["png","jpg","jpeg"],accept_multiple_files=True,key=f"batch_upload_{revision}")
        payloads=[]; valid=True; batch_id=None
        if uploads:
            if len(uploads)>MAX_BATCH:
                st.error(f"Select no more than {MAX_BATCH} images."); valid=False
            else:
                try:
                    for item in uploads:
                        data=item.getvalue(); validate_image(data); payloads.append(data)
                    if sum(map(len,payloads))>MAX_BATCH_BYTES:
                        st.error("Batch limit is 40 MiB."); valid=False
                    batch_id=hashlib.sha256(b"".join(hashlib.sha256(p).digest() for p in payloads)).hexdigest()
                    st.caption(f"{len(uploads)} files · {sum(map(len,payloads))/1024**2:.2f} MiB")
                    cols=st.columns(min(4,len(uploads)))
                    for i,(item,data) in enumerate(zip(uploads,payloads)):
                        cols[i%len(cols)].image(preview_image(data),caption=f"Image {i+1}",use_container_width=True)
                except InvalidImage as exc:
                    st.error(str(exc));valid=False
        if st.session_state.get("batch_id")!=batch_id:
            st.session_state.pop("batch_result",None);st.session_state["batch_id"]=batch_id
        consent=st.checkbox("All images are de-identified and permitted for research.",key=f"batch_consent_{revision}_{batch_id}")
        if st.button("Analyze batch",type="primary",disabled=not uploads or not valid or not consent,use_container_width=True):
            st.session_state.pop("batch_result",None)
            try:
                with st.spinner("Analyzing images sequentially…"):
                    st.session_state["batch_result"]=client.batch(payloads)
            except APIError as exc: error_box(exc)
    if st.session_state.get("batch_result"):
        results=st.session_state["batch_result"]["predictions"]
        rows=[]
        for r in results:
            rows.append({"Image":r["index"],"Dataset label":r["predicted_dataset_label"],
                         "Confidence":r["confidence"],"Review required":r["review_required"],
                         **r["probabilities"]})
        df=pd.DataFrame(rows)
        a,b,c=st.columns(3)
        a.metric("Images",len(rows)); b.metric("Review flagged",int(df["Review required"].sum()))
        c.metric("Mean model score",f'{df["Confidence"].mean():.1%}')
        st.dataframe(df,hide_index=True,use_container_width=True,
            column_config={k:st.column_config.NumberColumn(format="%.3f") for k in ["Confidence",*META["class_names"]]})
        st.download_button("Download batch CSV",df.to_csv(index=False),"lungvision_batch_results.csv","text/csv",use_container_width=True)
        st.caption("These are model scores and dataset labels, not clinical findings.")
elif page=="Model performance":
    hero("Model performance","Recorded internal holdout metrics and training comparisons from the supplied model bundle.")
    a,b,c,d=st.columns(4)
    a.metric("Accuracy",f'{METRICS["accuracy"]:.2%}')
    b.metric("Macro F1",f'{METRICS["macro_f1"]:.2%}')
    c.metric("Balanced accuracy",f'{METRICS["balanced_accuracy"]:.2%}')
    d.metric("ROC-AUC (macro OvR)",f'{METRICS["macro_ovr_roc_auc"]:.2%}')
    st.caption(f'Internal duplicate-group holdout: {METRICS["test_images"]:,} images · Not external clinical validation')
    overview,classification,training,calibration=st.tabs(["Dataset & models","Class results","Training history","Calibration"])
    with overview:
        l,r=st.columns(2)
        with l:
            chart("01_raw_distribution.png","Published raw dataset distribution")
            chart("04_split_distribution.png","Post-cleaning split")
        with r:
            chart("05_model_comparison.png","Validation Macro F1; winner selection")
            comparison=pd.read_csv(REPORT_DIR/"validation_model_comparison.csv").drop(columns=["checkpoint"])
            st.dataframe(comparison,hide_index=True,use_container_width=True)
        chart("03_intensity_distribution.png","Intensity and contrast: potential data-source confounding")
    with classification:
        per=pd.read_csv(REPORT_DIR/"test_per_class.csv")
        st.dataframe(per,hide_index=True,use_container_width=True)
        chart("07_confusion_matrix.png")
        chart("08_roc_pr_curves.png")
        st.caption("Normal and Lung Opacity have the most cross-confusion. Performance on different hospitals and patient populations remains unverified.")
    with training:
        chart("06_training_curves.png")
        st.dataframe(pd.read_csv(REPORT_DIR/"training_stages.csv").drop(columns=["checkpoint"]),hide_index=True,use_container_width=True)
    with calibration:
        a,b,c=st.columns(3)
        a.metric("Coverage at 65%",f'{METRICS["demo_coverage"]:.2%}')
        b.metric("Accepted-only accuracy",f'{METRICS["demo_selective_accuracy"]:.2%}')
        c.metric("Review flagged",f'{1-METRICS["demo_coverage"]:.2%}')
        chart("09_calibration.png")
        st.warning("Test calibration error rose slightly after validation-fitted temperature scaling. The threshold is demonstration-only and cannot establish clinical safety.")
        st.download_button("Download recorded metrics JSON",json.dumps(METRICS,indent=2),"lungvision_test_metrics.json","application/json")
else:
    hero("About & safety","Model provenance, intended use, limitations and privacy.")
    with st.container(border=True):
        st.subheader("Model card")
        st.write("Architecture: DenseNet121 (fine-tuned). Input: 224 × 224 RGB; embedded normalization. Output: four dataset labels.")
        st.write("Dataset: COVID-19 Radiography Database by Tawsifur Rahman and collaborators.")
        st.link_button("Dataset source","https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database")
        st.write("Developer: Arif Miah")
        st.link_button("GitHub","https://github.com/arif-miah-ai")
        st.link_button("LinkedIn","https://www.linkedin.com/in/arif-miahai/")
        st.json(META,expanded=False)
    with st.container(border=True):
        st.subheader("Important limitations")
        for limitation in META["limitations"]: st.write("• "+limitation)
        st.write("No diagnosis, triage, treatment, or health decision should rely on this output. Grad-CAM is not proof of abnormality.")
        st.subheader("Privacy")
        st.write("Use only de-identified permitted research images. Uploaded images are processed in memory or framework temporary upload storage; the app does not intentionally save images or record patient data. Results remain in the active Streamlit session until cleared. Hosted infrastructure may retain operational logs; do not upload personal or clinical records.")
st.divider()
st.caption("LungVision AI v1.0.0 · Research use only · Not a diagnostic device. No clinical decision-making.")
