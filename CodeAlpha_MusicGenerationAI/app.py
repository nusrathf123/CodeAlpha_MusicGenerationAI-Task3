"""
app.py
------
Interactive web UI for the AI Music Generator (CodeAlpha Task 3).

Run with:
    streamlit run app.py
"""
import os
import sys
import time

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from data_utils import load_vocab, midi_to_tokens
from generate import generate
from visualize import tokens_to_piano_roll
from audio_render import midi_to_wav
from metrics import compute_metrics
from data_utils import tokens_to_midi

ROOT = os.path.dirname(__file__)
CKPT_DIR = os.path.join(ROOT, "checkpoints")
OUT_DIR = os.path.join(ROOT, "outputs")

st.set_page_config(page_title="AI Music Generator", page_icon="🎵", layout="wide")

st.markdown("""
<style>
.big-title { font-size: 2.2rem; font-weight: 800; margin-bottom: 0; }
.subtitle { color: #888; margin-top: 0; }
.metric-box { background: #1e1e1e10; border-radius: 10px; padding: 10px 14px; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="big-title">🎵 AI Music Composer</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Attention-LSTM · Genre-conditioned · Music-theory aware · CodeAlpha Task 3</p>', unsafe_allow_html=True)

if not os.path.exists(os.path.join(CKPT_DIR, "model.pt")):
    st.error("No trained model found. Run `python src/train.py` first.")
    st.stop()

tok2idx, idx2tok, style2idx = load_vocab(os.path.join(CKPT_DIR, "vocab.pkl"))

with st.sidebar:
    st.header("🎛️ Composition Controls")
    style = st.selectbox("Style / Genre", list(style2idx.keys()))
    length = st.slider("Length (notes)", 20, 300, 120, step=10)
    temperature = st.slider("Temperature (creativity)", 0.2, 1.8, 1.0, step=0.05,
                             help="Lower = safe/predictable. Higher = adventurous/chaotic.")
    top_p = st.slider("Top-p (nucleus sampling)", 0.1, 1.0, 0.9, step=0.05,
                       help="Restricts sampling to the most likely tokens covering this probability mass.")
    theory_strength = st.slider("Music-theory correction", 0.0, 1.0, 0.6, step=0.05,
                                 help="How aggressively to snap notes back into the detected key.")
    seed = st.number_input("Random seed (0 = random each time)", min_value=0, value=0, step=1)
    generate_btn = st.button("🎼 Generate Music", type="primary", use_container_width=True)

col_info1, col_info2, col_info3 = st.columns(3)
col_info1.metric("Vocabulary size", len(tok2idx))
col_info2.metric("Styles available", len(style2idx))
col_info3.metric("Model", "Attention-LSTM")

st.divider()

if "last_tokens" not in st.session_state:
    st.session_state.last_tokens = None
    st.session_state.last_style = None

if generate_btn:
    with st.spinner("Composing..."):
        t0 = time.time()
        seed_val = None if seed == 0 else int(seed)
        tokens, used_style = generate(
            style=style, length=length, temperature=temperature,
            top_p=top_p, theory_strength=theory_strength, seed=seed_val,
        )
        elapsed = time.time() - t0

    ts = int(time.time())
    midi_path = os.path.join(OUT_DIR, "generated_samples", f"gen_{ts}.mid")
    png_path = os.path.join(OUT_DIR, "piano_rolls", f"gen_{ts}.png")
    wav_path = os.path.join(OUT_DIR, "audio", f"gen_{ts}.wav")
    os.makedirs(os.path.dirname(midi_path), exist_ok=True)
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)

    tokens_to_midi(tokens, midi_path)
    tokens_to_piano_roll(tokens, png_path, title=f"{used_style.title()} composition")
    midi_to_wav(midi_path, wav_path)

    st.session_state.last_tokens = tokens
    st.session_state.last_style = used_style
    st.session_state.last_paths = (midi_path, png_path, wav_path)
    st.success(f"Generated {len(tokens)} notes in {elapsed:.1f}s")

if st.session_state.last_tokens:
    tokens = st.session_state.last_tokens
    midi_path, png_path, wav_path = st.session_state.last_paths
    m = compute_metrics(tokens)

    left, right = st.columns([2, 1])
    with left:
        st.subheader("🎹 Piano Roll")
        st.image(png_path, use_container_width=True)
        st.subheader("🔊 Listen")
        with open(wav_path, "rb") as f:
            st.audio(f.read(), format="audio/wav")

    with right:
        st.subheader("📊 Quality Metrics")
        st.metric("Note count", m["n_notes"])
        st.metric("Pitch range (semitones)", m["pitch_range"])
        st.metric("Unique pitch classes / 12", m["unique_pitch_classes"])
        st.metric("Motif repetition", f"{m['repetition_score']*100:.0f}%")

        st.subheader("⬇️ Download")
        with open(midi_path, "rb") as f:
            st.download_button("Download MIDI (.mid)", f.read(),
                                file_name=os.path.basename(midi_path), use_container_width=True)
        with open(wav_path, "rb") as f:
            st.download_button("Download Audio (.wav)", f.read(),
                                file_name=os.path.basename(wav_path), use_container_width=True)
        with open(png_path, "rb") as f:
            st.download_button("Download Piano Roll (.png)", f.read(),
                                file_name=os.path.basename(png_path), use_container_width=True)
else:
    st.info("Set your controls in the sidebar and click **Generate Music** to compose a new piece.")

st.divider()
st.caption("CodeAlpha AI Internship — Task 3: Music Generation with AI. "
           "Built with PyTorch, music21 and Streamlit.")
