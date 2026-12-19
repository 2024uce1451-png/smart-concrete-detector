import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from datetime import datetime

from core.quality import assess_image_quality
from core.calibration import calibrate_with_aruco
from core.detector import CrackSegmenter
from core.measure import measure_cracks, build_overlay
from core.monitor import init_db, save_inspection, load_history, align_and_diff
from core.report import generate_pdf_report

st.set_page_config(page_title="Smart Concrete Crack Detector", layout="wide")
init_db()

@st.cache_resource
def get_segmenter():
    return CrackSegmenter()

segmenter = get_segmenter()

st.title("Smart AI Concrete Crack Detection & Monitoring")
st.caption("Low-Cost Smartphone-Only SHM System | IS 456:2000 Preliminary Visual Screening")

tab1, tab2, tab3 = st.tabs(["1. Inspect & Measure", "2. Historical Monitoring", "3. Capture Guide"])

with tab1:
    col_in, col_cfg = st.columns([2, 1])
    with col_in:
        uploaded = st.file_uploader("Upload Android Smartphone Concrete Photo", type=["jpg", "jpeg", "png"])
    with col_cfg:
        location_id = st.text_input("Location / Specimen ID", value="BEAM-A1-MID")
        element_type = st.selectbox("Structural Element", ["Beam", "Column", "Slab", "Wall", "Lab Prism"])
        exposure = st.selectbox("IS 456 Exposure Condition", ["Mild", "Moderate", "Severe"])
        marker_mm = st.number_input("ArUco Marker Size (mm)", value=50.0, step=5.0)
        threshold = st.slider("Detection Sensitivity Threshold", 0.15, 0.85, 0.45, 0.05)
        manual_scale = st.number_input("Manual Scale Fallback (mm/px, 0 = auto)", value=0.0, format="%.4f")

    if uploaded is not None:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        quality = assess_image_quality(img_bgr)
        if quality["passed"]:
            st.success(f"Image Quality OK | Sharpness: {quality['blur_score']} | Brightness: {quality['brightness']}")
        else:
            st.warning("Quality Warning: " + " ".join(quality["issues"]))

        cal_vis, mm_per_px, calibrated, cal_msg = calibrate_with_aruco(img_bgr, marker_mm)
        if not calibrated and manual_scale > 0:
            mm_per_px = manual_scale
            calibrated = True
            cal_msg = f"Using manual scale: {mm_per_px:.4f} mm/px"
        st.info(cal_msg)

        prob_map, mask, method_used = segmenter.predict(img_bgr, threshold=threshold)
        overlay_bgr = build_overlay(img_bgr, mask)
        metrics = measure_cracks(mask, mm_per_px, exposure)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Original / Calibrated Photo")
            st.image(cv2.cvtColor(cal_vis, cv2.COLOR_BGR2RGB), use_container_width=True)
        with c2:
            st.subheader(f"AI Segmentation Overlay ({method_used})")
            st.image(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Crack Length", f"{metrics['length_mm']} mm" if metrics["length_mm"] else f"{metrics['length_px']} px")
        m2.metric("95th %ile Width", f"{metrics['p95_width_mm']} mm" if metrics["p95_width_mm"] else f"{metrics['p95_width_px']} px")
        m3.metric("Uncertainty (±)", f"±{metrics['uncertainty_mm']} mm" if metrics["uncertainty_mm"] else "Uncalibrated")
        m4.metric("Pattern Class", metrics["pattern"])

        st.write(f"**Preliminary Screening:** {metrics['severity']} — {metrics['recommendation']}")
        notes = st.text_area("Field Observation Notes", placeholder="e.g., Dry surface, diffused daylight, 25 cm distance")

        if st.button("Save Inspection & Generate PDF Report"):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            orig_path = f"data/images/{location_id}_{ts}_orig.jpg"
            overlay_path = f"data/images/{location_id}_{ts}_overlay.jpg"
            cv2.imwrite(orig_path, img_bgr)
            cv2.imwrite(overlay_path, overlay_bgr)

            record = {
                "location_id": location_id,
                "element_type": element_type,
                "inspection_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "method": method_used,
                "exposure": exposure,
                "length_mm": metrics["length_mm"],
                "p95_width_mm": metrics["p95_width_mm"],
                "max_width_mm": metrics["max_width_mm"],
                "uncertainty_mm": metrics["uncertainty_mm"],
                "pattern": metrics["pattern"],
                "severity": metrics["severity"],
                "recommendation": metrics["recommendation"],
                "orig_path": orig_path,
                "overlay_path": overlay_path,
                "notes": notes,
            }
            save_inspection(record)
            pdf_bytes = generate_pdf_report(record, orig_path, overlay_path)
            st.success(f"Saved inspection for {location_id} to SQLite database.")
            st.download_button("Download PDF Inspection Report", pdf_bytes,
                               file_name=f"Crack_Report_{location_id}_{ts}.pdf", mime="application/pdf")

with tab2:
    st.subheader("Crack Progression & Inspection History")
    all_df = load_history()
    if all_df.empty:
        st.info("No inspections saved yet. Run an analysis in Tab 1 and save it.")
    else:
        loc_list = sorted(all_df["location_id"].unique().tolist())
        selected_loc = st.selectbox("Filter by Location ID", ["All"] + loc_list)
        df = all_df if selected_loc == "All" else load_history(selected_loc)
        st.dataframe(df[["inspection_date", "location_id", "element_type", "length_mm", "p95_width_mm", "pattern", "severity"]],
                     use_container_width=True)

        if selected_loc != "All" and len(df) >= 2 and df["p95_width_mm"].notna().any():
            fig, ax = plt.subplots(figsize=(8, 3.2))
            ax.plot(df["inspection_date"], df["p95_width_mm"], marker="o", label="95th %ile Width (mm)")
            ax.set_ylabel("Width (mm)")
            ax.set_title(f"Crack Width Trend - {selected_loc}")
            ax.grid(True, linestyle="--", alpha=0.5)
            plt.xticks(rotation=25)
            st.pyplot(fig)

            # Side-by-side aligned visual comparison of earliest vs latest
            p_first, p_last = df.iloc[0]["orig_path"], df.iloc[-1]["orig_path"]
            if os.path.exists(p_first) and os.path.exists(p_last):
                img1, img2 = cv2.imread(p_first), cv2.imread(p_last)
                aligned, ok = align_and_diff(img1, img2)
                st.subheader("Baseline vs. Latest Comparison" + (" (ORB Aligned)" if ok else " (Resized)"))
                bc1, bc2 = st.columns(2)
                bc1.image(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB), caption=f"Baseline: {df.iloc[0]['inspection_date']}", use_container_width=True)
                bc2.image(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB), caption=f"Latest: {df.iloc[-1]['inspection_date']}", use_container_width=True)

with tab3:
    st.markdown("""
    ### Smartphone Capture Standard Operating Procedure (SOP)
    1. Run `python generate_aruco.py` and print **`aruco_50mm.png`** at **100% scale** on matte paper (avoid glossy lamination glare).
    2. Tape the card flat beside the crack on the concrete surface (same plane).
    3. Hold your Android camera **20-35 cm** away, parallel to the wall (perpendicular view).
    4. Use diffused daylight/shade; tap the crack to lock focus; avoid flash.
    5. Run `streamlit run app.py` to upload, calibrate, measure, track, and export PDFs.
    """)
