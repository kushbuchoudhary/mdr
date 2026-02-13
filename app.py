import streamlit as st
import tempfile
import io
import os
import cv2
import pandas as pd
from face_utils import register_face, load_known_faces, recognize_faces
from video_utils import trace_contacts, distance
from risk_model import predict_risk

# Page Configuration
st.set_page_config(
    page_title="MDR Contact Tracing System",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS: professional / clinical theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    :root{
        --bg:#f6f8fb;
        --card:#ffffff;
        --muted:#6b7280;
        --accent:#0b74de;
        --accent-2:#075985;
        --glass: rgba(255,255,255,0.6);
        --shadow: 0 6px 18px rgba(15,23,42,0.08);
    }

    html, body, .main, .stApp {
        background: var(--bg) !important;
        font-family: Inter, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial;
        color: #0f172a;
    }

    /* Header styling */
    .header-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: var(--accent-2);
        text-align: center;
        margin-bottom: 0.2rem;
        letter-spacing: 0.6px;
    }

    .header-sub {
        color: var(--muted);
        text-align: center;
        margin-bottom: 1rem;
        font-size: 0.95rem;
    }

    /* Cards */
    .info-card {
        background: var(--card);
        border-radius: 10px;
        padding: 1.25rem;
        margin: 0.5rem 0;
        box-shadow: var(--shadow);
        border: 1px solid rgba(15,23,42,0.04);
    }

    .metric-box {
        background: linear-gradient(180deg, rgba(11,116,222,0.06), rgba(7,89,133,0.03));
        border-radius: 10px;
        padding: 0.9rem;
        text-align: center;
        box-shadow: 0 4px 12px rgba(11,116,222,0.03);
    }

    /* Risk badges */
    .risk-critical { background: #fff6f6; border-left: 4px solid #ef4444; padding:1rem; border-radius:8px; }
    .risk-high { background: #fffaf0; border-left: 4px solid #f59e0b; padding:1rem; border-radius:8px; }
    .risk-low { background: #f0fdf4; border-left: 4px solid #10b981; padding:1rem; border-radius:8px; }

    /* Buttons */
    div.stButton > button {
        background: linear-gradient(90deg,var(--accent),var(--accent-2)) !important;
        color: white !important;
        border: none !important;
        padding: 0.6rem 1rem !important;
        border-radius: 8px !important;
        box-shadow: 0 6px 18px rgba(11,116,222,0.12) !important;
    }

    /* File uploader preview */
    .stImage>img{ border-radius:8px; box-shadow: 0 6px 18px rgba(2,6,23,0.06); }

    /* Sidebar */
    .css-1d391kg .stSidebar { background: linear-gradient(180deg, #ffffff, #f8fafc) !important; }

    /* Small responsiveness tweaks */
    @media (max-width: 640px){
        .header-title{ font-size:1.5rem }
    }
</style>
""", unsafe_allow_html=True)

# Header Section
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown('<div class="header-title">🦠 MDR BIOENGINEERING<br>CONTACT TRACING SYSTEM</div>', unsafe_allow_html=True)

# Sidebar Information
with st.sidebar:
    st.markdown("### 📊 System Information")
    st.info("🔬 Multi-Drug Resistant Pathogen Detection & Contact Network Analysis")
    
    st.markdown("---")
    st.markdown("### 🎯 Features")
    st.markdown("""
    - **Face Recognition**: Biometric identification
    - **Contact Detection**: AI-powered proximity analysis
    - **Risk Assessment**: Machine learning risk prediction
    - **Data Persistence**: Patient record management
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ System Status")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Status", "🟢 Active")
    with col2:
        st.metric("Version", "v1.0")

    # Registered staff listing (dynamic)
    st.markdown("---")
    st.markdown("### 🧾 Registered Staff")
    if os.path.exists("mdr_data.csv"):
        try:
            df_reg = pd.read_csv("mdr_data.csv")
            if df_reg.empty:
                st.write("No registered staff yet")
            else:
                for _, r in df_reg.iterrows():
                    status_text = "🔴 Positive" if int(r.get("mdr_status", 0)) == 1 else "🟢 Negative"
                    st.write(f"- {r.get('person_id')} — {status_text}")
        except Exception:
            st.write("Unable to read registry file")
    else:
        st.write("No registered staff yet")

# Main Tabs
tab1, tab2, tab3 = st.tabs(["🏥 Patient Registry", "🎥 Contact Analysis", "📈 Risk Dashboard"])

# ============ TAB 1: PATIENT REGISTRATION ============
with tab1:
    st.markdown("### Patient Biometric Registration")
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("**📋 Patient Information**")
        
        pid = st.text_input("Patient ID", placeholder="Enter unique patient identifier")
        status = st.selectbox("MDR Status Classification", 
                             ["🟢 Negative", "🔴 Positive"],
                             help="Select if patient is MDR positive or negative")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("**📷 Biometric Data**")
        
        photo = st.file_uploader("Upload Facial Biometric Image", 
                                type=["jpg", "png", "jpeg"],
                                help="High-quality face image for recognition model")
        
        if photo:
            st.image(photo, caption="Preview", use_column_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Registration Button
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔬 REGISTER PATIENT", use_container_width=True, type="primary"):
            if pid and photo:
                with st.spinner("🔄 Processing biometric data..."):
                    try:
                        mdr_val = 1 if "Positive" in status else 0
                        register_face(pid, photo, mdr_val)
                        st.success("✅ Patient registration successful")
                        st.balloons()
                    except ValueError as e:
                        st.error(f"❌ Face Detection Error: {str(e)}")
                    except Exception as e:
                        st.error(f"❌ Registration failed: {str(e)}")
            else:
                st.warning("⚠️ Please complete all required fields")

# ============ TAB 2: CONTACT TRACING ============
with tab2:
    st.markdown("### Video-Based Contact Network Analysis")
    
    video = st.file_uploader("Upload Surveillance Video", 
                            type=["mp4", "avi", "mov", "mkv"],
                            help="Video file for contact detection analysis")

    if video:
        st.markdown("---")
        # Progress indicator
        progress_bar = st.progress(0)
        status_text = st.empty()

        status_text.markdown("**🔄 Processing video...**")
        progress_bar.progress(10)

        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp.write(video.read())
        temp.close()

        status_text.markdown("**🔍 Analyzing & annotating video...**")
        progress_bar.progress(25)

        known_encodings, known_names = load_known_faces()

        # Prepare video reader/writer
        cap = cv2.VideoCapture(temp.name)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        out_writer = cv2.VideoWriter(out_temp.name, fourcc, fps, (width, height))

        contact_frames = 0
        encounters = 0
        contacts = {}  # (a,b) -> frames

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        processed = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            locations, names = recognize_faces(frame, known_encodings, known_names)

            # draw boxes and names
            centers = []
            for loc, nm in zip(locations, names):
                top, right, bottom, left = loc
                cv2.rectangle(frame, (left, top), (right, bottom), (11,116,222), 2)
                cv2.putText(frame, nm, (left, top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (11,116,222), 2)
                cx = (left + right) // 2
                cy = (top + bottom) // 2
                centers.append(((cx, cy), nm, loc))

            # detect close pairs
            if len(centers) > 1:
                for i in range(len(centers)):
                    for j in range(i + 1, len(centers)):
                        name_i = centers[i][1]
                        name_j = centers[j][1]
                        # skip unknowns for registry-based contacts
                        if name_i == "Unknown" or name_j == "Unknown":
                            continue

                        d = distance(centers[i][2], centers[j][2])
                        if d < 100:
                            contact_frames += 1
                            encounters += 1
                            pair = tuple(sorted([name_i, name_j]))
                            contacts[pair] = contacts.get(pair, 0) + 1
                            # draw connecting line
                            cv2.line(frame, centers[i][0], centers[j][0], (0, 180, 0), 2)

            out_writer.write(frame)

            processed += 1
            if total_frames:
                progress = 25 + int((processed / total_frames) * 65)
                progress_bar.progress(min(progress, 90))

        cap.release()
        out_writer.release()

        # derive metrics
        duration = contact_frames / (fps or 30)
        frequency = encounters

        progress_bar.progress(95)
        status_text.markdown("**✅ Analysis complete!**")

        # Save contacts CSV
        contacts_rows = []
        for (a, b), frames_cnt in contacts.items():
            contacts_rows.append({
                "person_a": a,
                "person_b": b,
                "contact_frames": frames_cnt,
                "duration_sec": round(frames_cnt / (fps or 30), 2)
            })
        contacts_df = pd.DataFrame(contacts_rows)
        contacts_csv = None
        if not contacts_df.empty:
            contacts_csv = contacts_df.to_csv(index=False).encode("utf-8")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            avg_distance = st.slider("Physical Distance (pixels)", 
                                     min_value=20, max_value=300, value=100,
                                     help="Average proximity between individuals")
        
        with col2:
            contact_duration = st.number_input("Contact Duration (sec)", 
                                              min_value=0.0, value=float(duration),
                                              help="Total contact time")
        
        with col3:
            contact_frequency = st.number_input("Contact Frequency", 
                                               min_value=0, value=int(frequency),
                                               help="Number of contact events")
        
        progress_bar.progress(100)
        status_text.markdown("**✅ Analysis complete!**")
        
        # Risk Assessment
        risk = predict_risk(avg_distance, contact_duration, contact_frequency)
        
        st.markdown("---")
        st.markdown("### 📊 Exposure Assessment Results")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Duration", f"{round(contact_duration, 2)}s")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Frequency", int(contact_frequency))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Distance", f"{avg_distance}px")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Risk Score", f"{risk}%")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Risk Level Indicator
        st.markdown("---")
        st.markdown("### 🚨 Risk Classification")
        
        if risk > 60:
            st.markdown('<div class="risk-critical">', unsafe_allow_html=True)
            st.error("🔴 **CRITICAL EXPOSURE RISK**")
            st.markdown("""
            **Assessment**: High probability of MDR transmission
            - **Recommendation**: Immediate isolation & testing required
            - **Action**: Alert epidemiology team for contact tracing
            """)
            st.markdown('</div>', unsafe_allow_html=True)
        elif risk > 30:
            st.markdown('<div class="risk-high">', unsafe_allow_html=True)
            st.warning("🟠 **ELEVATED EXPOSURE RISK**")
            st.markdown("""
            **Assessment**: Moderate probability of transmission
            - **Recommendation**: Quarantine & monitoring advised
            - **Action**: Schedule follow-up testing
            """)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="risk-low">', unsafe_allow_html=True)
            st.success("🟢 **LOW EXPOSURE RISK**")
            st.markdown("""
            **Assessment**: Minimal transmission probability
            - **Recommendation**: Standard precautions sufficient
            - **Action**: Routine surveillance continues
            """)
            st.markdown('</div>', unsafe_allow_html=True)

        # Output artifacts: annotated video and contacts report
        st.markdown("---")
        st.markdown("### 🧾 Analysis Outputs")

        try:
            # Annotated video download
            with open(out_temp.name, "rb") as f:
                annotated_bytes = f.read()
            st.download_button("Download annotated video", annotated_bytes, file_name="annotated_video.mp4", mime="video/mp4")
        except Exception:
            st.write("Annotated video not available")

        if contacts_csv is not None:
            st.download_button("Download contacts CSV", contacts_csv, file_name="contacts_report.csv", mime="text/csv")
            st.markdown("**Detected Contact Pairs**")
            st.dataframe(contacts_df)
        else:
            st.info("No contacts detected in this video")

# ============ TAB 3: DASHBOARD ============
with tab3:
    st.markdown("### 📈 System Analytics Dashboard")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.metric("Total Patients", "0", delta="Not Available")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.metric("Active Cases", "0", delta="Not Available")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.metric("Contact Networks", "0", delta="Not Available")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.info("📊 Dashboard data will populate as you register patients and process videos")
