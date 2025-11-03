# app.py
"""
Forensic-Grade Face Recognition Portal (Streamlit)
Restored: Full detailed lineup cards + extended profile + law-enforcement dashboard style.

How to run:
    streamlit run app.py

Notes:
- Expects config.py to define:
    MODEL_PATHS : dict of model name -> local .pkl path
    FACIAL_CSV  : path to facial_features_final.csv
    SAMPLE_IMAGE_PATH : path to a demo image
    WATERMARK_BASE64 : base64 string for watermark (can be empty "")
- Replace compute_201_features(...) and compute_vgg_embedding(...) with your real extractors.
- This file contains placeholders (random features or random vgg) for demo.
"""

import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import pandas as pd
import cv2
import os, glob, io, time, base64
from datetime import datetime
import joblib
import config
from sklearn.metrics.pairwise import cosine_similarity
import glob

# ---------------- page config ----------------
st.set_page_config(page_title="National Forensic Face Recognition Portal",
                   layout="wide",
                   initial_sidebar_state="expanded")

# ---------------- styling ----------------
CSS = """
<style>
/* body and card */
body { background-color: #0b1220; color: #e6eef5; }
h1,h2,h3,h4 { color: #f1f5f9; margin: 0; padding: 0; }
.card {
  background-color: rgba(255,255,255,0.02);
  padding: 14px;
  border-radius: 10px;
  border: 1px solid rgba(255,255,255,0.03);
  box-shadow: 0 6px 18px rgba(0,0,0,0.6);
  margin-bottom: 16px;
}
.muted { color: #9aa7b2; font-size:13px; }
.small { font-size:12px; color:#9aa7b2; }
.match-name { font-weight:700; font-size:16px; color:#ffffff; }
.score-tiny { font-weight:600; color:#a6ffcb; }
.pill { padding:6px 10px; border-radius:20px; font-weight:600; font-size:13px; }
.gold { background: linear-gradient(90deg,#bfa05a,#d9c38d); color:#072022; }
.badge { background: rgba(255,255,255,0.03); padding:6px 10px; border-radius:6px; color:#e6eef5; }
.left-label { color:#ffd04d; font-weight:700; text-align:center; margin-bottom:6px; }
.progress-bar-wrap { background: rgba(255,255,255,0.02); padding:8px; border-radius:8px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# watermark
if getattr(config, "WATERMARK_BASE64", ""):
    st.markdown(f"""
    <div style="position:fixed;top:30%;left:20%;opacity:0.06;transform:rotate(-20deg);pointer-events:none;z-index:0;">
      <img src="data:image/png;base64,{config.WATERMARK_BASE64}" style="width:700px;">
    </div>
    """, unsafe_allow_html=True)


# ---------------- caching load ----------------
@st.cache_resource
def load_models_and_data():
    models = {}
    for name, path in config.MODEL_PATHS.items():
        try:
            if os.path.exists(path):
                models[name] = joblib.load(path)
            else:
                models[name] = None
        except Exception as e:
            models[name] = None
            print(f"Error loading {name}: {e}")

    df = None
    if os.path.exists(config.FACIAL_CSV):
        try:
            df = pd.read_csv(config.FACIAL_CSV)
        except Exception as e:
            print("CSV load error:", e)
            df = None
    return models, df


models, facial_df = load_models_and_data()


# ---------------- helper functions ----------------
def get_image_from_csv_or_folder(idx_or_name):
    """
    Try to get an image path by:
    1) If facial_df has an image path column, try that for the given index.
    2) Otherwise try to find a file in data/Main_Dataset_Raw/grayscale_output_with_filenames matching idx_or_name.*
    Returns PIL.Image or None
    """
    # 1) if idx_or_name is integer (index)
    try:
        if facial_df is not None and isinstance(idx_or_name, int):
            # common column names
            for col in ['image_path', 'img_path', 'Image', 'path', 'image', 'filepath', 'file']:
                if col in facial_df.columns:
                    p = facial_df.iloc[idx_or_name][col]
                    if isinstance(p, str) and os.path.exists(p):
                        try:
                            return Image.open(p).convert('RGB')
                        except Exception:
                            pass
    except Exception:
        pass

    # 2) try pattern search by name or id
    base_dir = os.path.join("data", "Main_Dataset_Raw", "grayscale_output_with_filenames")
    if not os.path.exists(base_dir):
        # try unzip folder alternative
        base_dir = os.path.join("data", "Main_Dataset_Raw")
    if os.path.exists(base_dir):
        patterns = [
            f"{idx_or_name}.*",
            f"*{idx_or_name}*.*"
        ]
        for patt in patterns:
            matches = glob.glob(os.path.join(base_dir, patt))
            if matches:
                try:
                    return Image.open(matches[0]).convert('RGB')
                except Exception:
                    pass
    return None


def draw_box_on_pil(pil_img, boxes):
    """
    Draw boxes on PIL image. Accepts OpenCV format detectMultiScale output:
    boxes: iterable of (x, y, w, h) OR (x1, y1, x2, y2).
    Handles both safely.
    """
    draw = ImageDraw.Draw(pil_img)
    for b in boxes:
        if len(b) == 4:
            x, y, w, h = b
            # if user passed x1,x2 style, detect negative or large values and adjust
            if w > 0 and h > 0:
                x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
            else:
                # assume already x1,y1,x2,y2
                x1, y1, x2, y2 = map(int, b)
        else:
            # fallback: try to unpack as x1,y1,x2,y2
            x1, y1, x2, y2 = map(int, b[:4])
        # clamp coordinates inside image bounds (safe draw)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = max(x1, x2)
        y2 = max(y1, y2)
        draw.rectangle([(x1, y1), (x2, y2)], outline=(191, 160, 90), width=4)
    return pil_img


def extract_faces_opencv(image):
    """
    Detects faces in the given image using OpenCV Haar Cascade.
    Returns list of (x, y, w, h). Always returns a Python list (never numpy array).
    """
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if faces is None:
        return []
    # convert numpy array to list of tuples
    return [tuple(map(int, f)) for f in faces] if len(faces) > 0 else []


# ---------------- feature & embedding placeholders ----------------
# Replace these with your real extractors
def compute_201_features_from_pil(pil_img):
    # TODO: replace with real extractor
    vec = np.random.rand(201).astype(float)
    return np.nan_to_num(vec)


def compute_vgg_embedding_from_pil(pil_img):
    # TODO: replace with real VGG embedding extractor that produces 4096-d vector
    if models.get('dataset_embeddings') is not None:
        emb = np.asarray(models.get('dataset_embeddings'))
        if emb.ndim == 2:
            d = emb.shape[1]
            return np.random.rand(d).astype(float)
    return np.random.rand(4096).astype(float)


# ---------------- Stage functions ----------------
def stage1_cosine_query(features, facial_df, models, topn=10):
    """Compare 201d features (query) with facial_df numeric feature columns (assumed 201-d)."""
    if facial_df is None:
        return []
    feat_cols = [c for c in facial_df.columns if pd.api.types.is_numeric_dtype(facial_df[c])]
    if len(feat_cols) == 0:
        return []
    X = facial_df[feat_cols].values.astype(float)  # N x D
    q = np.asarray(features, dtype=float).reshape(1, -1)
    scaler = models.get('scaler')
    if scaler is not None:
        try:
            X = scaler.transform(X)
            q = scaler.transform(q)
        except Exception:
            pass
    X = np.nan_to_num(X)
    q = np.nan_to_num(q)
    if q.shape[1] != X.shape[1]:
        st.error(f"Feature-dimension mismatch: query {q.shape[1]} vs dataset {X.shape[1]}")
        return []
    sims = cosine_similarity(q, X)[0]
    idx = np.argsort(sims)[::-1][:topn]
    results = []
    name_col = next((c for c in ['name', 'Name', 'full_name', 'fullname', 'fullName'] if c in facial_df.columns), None)
    for j in idx:
        label = str(facial_df.iloc[j][name_col]) if name_col else str(j)
        results.append((label, float(sims[j]), int(j)))
    return results


def stage2_lda_rerank(features, models, candidate_indices, facial_df, topn=5):
    lda = models.get('lda_model')
    if lda is None or facial_df is None or not candidate_indices:
        return []
    feat_cols = [c for c in facial_df.columns if pd.api.types.is_numeric_dtype(facial_df[c])]
    if not feat_cols:
        return []
    X = facial_df[feat_cols].values.astype(float)
    scaler = models.get('scaler')
    if scaler is not None:
        try:
            X = scaler.transform(X)
        except Exception:
            pass
    q = np.asarray(features, dtype=float).reshape(1, -1)
    try:
        q_lda = lda.transform(q)
        cand_X = X[candidate_indices]
        c_lda = lda.transform(cand_X)
        sims = cosine_similarity(q_lda, c_lda)[0]
        order = np.argsort(sims)[::-1][:topn]
        res = []
        name_col = next((c for c in ['name', 'Name', 'full_name'] if c in facial_df.columns), None)
        for pos in order:
            idx = int(candidate_indices[pos])
            label = str(facial_df.iloc[idx][name_col]) if name_col else str(idx)
            res.append((label, float(sims[pos]), idx))
        return res
    except Exception as e:
        st.warning("LDA transform error: " + str(e))
        return []


def stage3_vgg_verify(candidate_indices, models, query_vgg=None, topn=5):
    deep_emb = models.get('dataset_embeddings')
    if deep_emb is None:
        return [(int(idx), float(np.random.rand())) for idx in candidate_indices[:topn]]
    deep_emb = np.asarray(deep_emb, dtype=float)
    if query_vgg is None:
        return [(int(idx), float(np.random.rand())) for idx in candidate_indices[:topn]]
    q = np.asarray(query_vgg, dtype=float).reshape(1, -1)
    q = np.nan_to_num(q)
    cand_idx = [int(i) for i in candidate_indices]
    try:
        cand_emb = deep_emb[cand_idx]
        sims = cosine_similarity(q, cand_emb)[0]
        pairs = [(int(cand_idx[i]), float(sims[i])) for i in range(len(cand_idx))]
        pairs = sorted(pairs, key=lambda x: x[1], reverse=True)[:topn]
        return pairs
    except Exception:
        try:
            all_sims = cosine_similarity(q, deep_emb)[0]
            pairs = [(int(i), float(all_sims[i])) for i in candidate_indices]
            pairs = sorted(pairs, key=lambda x: x[1], reverse=True)[:topn]
            return pairs
        except Exception as e:
            st.error("VGG verification failed: " + str(e))
            return []


# ---------------- detailed visualization ----------------
def render_match_card(rank, name, score, idx, facial_df):
    with st.container():
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        cols = st.columns([1, 2])
        with cols[0]:
            img = get_image_from_csv_or_folder(idx)
            if img is not None:
                st.image(img, use_container_width=True)
            else:
                st.image(Image.new('RGB', (350, 350), color=(24, 24, 24)), use_container_width=True)
        with cols[1]:
            st.markdown(f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                        f"<div><span class='match-name'>Rank #{rank}: {name}</span><div class='small muted'>ID: {idx}</div></div>"
                        f"<div><span class='pill gold'>{score:.4f}</span></div></div>", unsafe_allow_html=True)
            try:
                prog = min(max(float(score), 0.0), 1.0)
            except Exception:
                prog = 0.0
            st.markdown("<div class='progress-bar-wrap'>", unsafe_allow_html=True)
            st.progress(prog)
            st.markdown("</div>", unsafe_allow_html=True)
            meta_cols = ['age', 'gender', 'nationality', 'source', 'captured_date', 'remarks']
            available_meta = {c: facial_df.iloc[idx][c] for c in facial_df.columns if
                              c in meta_cols} if facial_df is not None else {}
            if available_meta:
                st.markdown("<div style='margin-top:8px;'>", unsafe_allow_html=True)
                for k, v in available_meta.items():
                    st.markdown(f"<div class='small muted'><strong>{k.title()}:</strong> {v}</div>",
                                unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            # FIXED: Make buttons horizontal with proper spacing
            btns = st.columns(3)
            with btns[0]:
                if st.button(f"Flag #{rank}", key=f"flag_{idx}_{time.time()}", use_container_width=True):
                    st.warning(f"Record {name} flagged for review.")
            with btns[1]:
                if st.button(f"Profile #{rank}", key=f"profile_{idx}_{time.time()}", use_container_width=True):
                    st.info(f"Opening detailed profile for {name} (index {idx})")
                    show_detailed_profile(idx)
            with btns[2]:
                if st.button(f"Save #{rank}", key=f"save_{idx}_{time.time()}", use_container_width=True):
                    st.success("Evidence saved to repository (placeholder).")
        st.markdown("</div>", unsafe_allow_html=True)


def show_detailed_profile(dataset_idx):
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    cols = st.columns([1,2])
    with cols[0]:
        img = get_image_from_csv_or_folder(dataset_idx)
        if img is not None:
            st.image(img, use_container_width=True)
        else:
            st.image(Image.new('RGB', (350,350), color=(24,24,24)), use_container_width=True)
    with cols[1]:
        st.markdown("### Metadata")
        if facial_df is not None:
            row = facial_df.iloc[dataset_idx]
            for c in row.index:
                if isinstance(row[c], (str, int, float)) and len(str(row[c])) < 150:
                    st.markdown(f"**{c}**: {row[c]}")
        if models.get('dataset_embeddings') is not None:
            st.markdown("**Deep embedding available**")
        else:
            st.markdown("**Deep embedding: not available**")
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------- auxiliary: detailed lineup function --------------
def show_lineup_detailed(subject_img_pil, final_results, facial_df):
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align:center; color:#e6eef5;'>Facial Recognition Analysis: The Lineup</h2>", unsafe_allow_html=True)
    left_col, right_col = st.columns([1.25, 2.5])
    with left_col:
        st.markdown("<h4 style='color:yellow; text-align:center;'>SUBJECT</h4>", unsafe_allow_html=True)
        st.image(subject_img_pil, use_container_width=True)
    with right_col:
        match_count = min(len(final_results), 5)
        grid_cols = st.columns(2)
        for i in range(min(4, match_count)):
            label, score, idx = final_results[i]
            col = grid_cols[i % 2]
            with col:
                render_match_card(i+1, label, score, idx, facial_df)
        if match_count >= 5:
            st.markdown("---")
            label, score, idx = final_results[4]
            st.markdown(f"**Rank #5:** {label} — Score: {score:.4f}")
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------- Fix for Arrow serialization issues ----------------
def clean_logs_for_dataframe(logs):
    """Clean log entries to make them Arrow-serializable"""
    cleaned_logs = []
    for log in logs:
        cleaned_log = {}
        for key, value in log.items():
            if key in ['stage1', 'stage2', 'stage3', 'final']:
                # Convert tuples/lists to strings for complex nested structures
                cleaned_log[key] = str(value)
            else:
                cleaned_log[key] = value
        cleaned_logs.append(cleaned_log)
    return cleaned_logs


# ------------------ Sidebar & Navigation ------------------
st.sidebar.title("National Forensic Portal")
menu = st.sidebar.radio("Navigate", ['Home', 'Image Recognition', 'Live Surveillance', 'Logs & Reports', 'About'])

if 'forensic_logs' not in st.session_state:
    st.session_state.forensic_logs = []

# ------------------ Pages ------------------
if menu == "Home":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.title("⚖️ National Forensic Face Recognition Portal")
    st.markdown("""
    **Multi-stage forensic recognition**: handcrafted geometry features → LDA re-rank → deep VGG verification.
    Use responsibly. This portal is designed for educational / authorized government work.
    """)
    st.markdown("</div>", unsafe_allow_html=True)
    left, right = st.columns([2, 1])
    with left:
        st.header("Quick Demo")
        st.markdown(
            "Upload an image on **Image Recognition** to run the 3-stage pipeline. Use the Live Surveillance page for camera capture.")
    with right:
        st.header("System Status")
        for k, v in models.items():
            st.markdown(f"- **{k}**: {'Loaded' if v is not None else 'MISSING'}")
        st.markdown(f"- **Facial CSV**: {'Loaded' if facial_df is not None else 'MISSING'}")

elif menu == "Image Recognition":
    st.title("🔎 Image Recognition")
    st.write("Upload a suspect image to run the forensic pipeline (Stage 1 → Stage 2 → Stage 3).")
    uploaded = st.file_uploader("Upload one or more images", type=["jpg", "jpeg", "png"], accept_multiple_files=False)
    use_demo = st.button("Use Demo Image")
    if use_demo and os.path.exists(config.SAMPLE_IMAGE_PATH):
        uploaded = open(config.SAMPLE_IMAGE_PATH, "rb")
    if uploaded:
        if hasattr(uploaded, "read"):
            content = uploaded.read()
            img = Image.open(io.BytesIO(content)).convert("RGB")
        else:
            img = Image.open(uploaded).convert("RGB")
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.image(img, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        with st.spinner("Detecting faces..."):
            boxes = extract_faces_opencv(np.array(img))
            if len(boxes) == 0:
                st.warning("Fallback detector found no faces — ensure frontal face.")
        ann = img.copy()
        if len(boxes) > 0:
            ann = draw_box_on_pil(ann, boxes)
            st.image(ann, caption="Annotated faces", width=560)
        all_final = []
        for i, b in enumerate(boxes or [(0, 0, img.width, img.height)]):
            # b might be (x,y,w,h) or (x1,y1,x2,y2) depending on source; handle both
            if len(b) == 4:
                x, y, w, h = b
                x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
            else:
                x1, y1, x2, y2 = map(int, b[:4])
            # clamp
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.width, x2), min(img.height, y2)
            face_crop = img.crop((x1, y1, x2, y2)).convert("RGB")
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown(f"### Face #{i + 1} analysis")
            with st.spinner("Extracting 201 forensic features (Stage 1)..."):
                features_201 = compute_201_features_from_pil(face_crop)
            st.success("Stage 1: features extracted")
            with st.spinner("Running Stage 1: Cosine similarity (201-d)..."):
                stage1 = stage1_cosine_query(features_201, facial_df, models, topn=10)
                time.sleep(0.2)
            st.write("Top candidates (Stage 1 - Cosine):")
            st.write(stage1)
            candidate_indices = [t[2] for t in stage1]
            with st.spinner("Running Stage 2: LDA re-ranking..."):
                stage2 = stage2_lda_rerank(features_201, models, candidate_indices, facial_df, topn=5)
                time.sleep(0.2)
            if stage2:
                st.write("Stage 2 (LDA) shortlist:")
                st.write(stage2)
            else:
                st.info("Stage 2 not available or returned no re-ranking; using Stage1 shortlist.")
                stage2 = [(t[0], t[1], t[2]) for t in stage1[:5]]
            with st.spinner("Running Stage 3: Deep verification (VGG)..."):
                query_vgg = compute_vgg_embedding_from_pil(face_crop)
                stage3 = stage3_vgg_verify([t[2] for t in stage2], models, query_vgg=query_vgg, topn=5)
                time.sleep(0.2)
            st.write("Stage 3 (VGG) verification:")
            st.write(stage3)
            final = []
            if stage3:
                name_col = next((c for c in ['name', 'Name', 'full_name'] if c in facial_df.columns), None)
                for idx, score in stage3:
                    label = str(facial_df.iloc[idx][name_col]) if name_col else str(idx)
                    final.append((label, float(score), int(idx)))
            elif stage2:
                final = stage2
            else:
                final = stage1[:5]
            st.write("Final aggregated ranking:")
            st.write(final)
            log_entry = {
                'timestamp': datetime.now().isoformat(),
                'image': getattr(uploaded, "name", "demo"),
                'face_index': i,
                'stage1': stage1,
                'stage2': stage2,
                'stage3': stage3,
                'final': final
            }
            st.session_state.forensic_logs.append(log_entry)
            show_lineup_detailed(face_crop, final, facial_df)
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Upload an image to run recognition or click Use Demo Image.")

elif menu == "Live Surveillance":
    st.title("🎥 Live Surveillance")
    st.info("Experimental: capture a single frame using camera input below.")
    cam = st.camera_input("Capture frame (single snapshot)")
    if cam:
        frame = Image.open(cam).convert("RGB")
        st.image(frame)
        boxes = extract_faces_opencv(np.array(frame))
        ann = draw_box_on_pil(frame.copy(), boxes)
        st.image(ann, caption="Detected faces")

elif menu == "Logs & Reports":
    st.title("📄 Logs & Reports")
    if st.session_state.forensic_logs:
        # Use the cleaned logs for dataframe display
        cleaned_logs = clean_logs_for_dataframe(st.session_state.forensic_logs)
        logs_df = pd.DataFrame(cleaned_logs)
        st.dataframe(logs_df)

        if st.button("Export logs CSV"):
            # Use original logs for CSV export (more detailed)
            csv = pd.json_normalize(st.session_state.forensic_logs).to_csv(index=False)
            b64 = base64.b64encode(csv.encode()).decode()
            href = f'<a href="data:file/csv;base64,{b64}" download="forensic_logs.csv">Download logs</a>'
            st.markdown(href, unsafe_allow_html=True)
    else:
        st.warning("No logs for this session.")

elif menu == "About":
    st.title("About")
    st.markdown("""
    **National Forensic Face Recognition Portal**

    - Developer: Sagar Panja
    - Multi-stage pipeline: handcrafted features (201) → LDA → VGG deep verification
    - For research & authorized educational use only
    """)

# End of file