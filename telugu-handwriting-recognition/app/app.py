import streamlit as st
import numpy as np
import pickle
import time
from PIL import Image
from tensorflow.keras.models import load_model
from utils.preprocess import preprocess_image

st.set_page_config(
    page_title="అక్షరదృష్టి · Aksharadrishti",
    page_icon="⬡",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=Bebas+Neue&family=Outfit:wght@300;400;500;600;700;900&family=Noto+Sans+Telugu:wght@400;700&display=swap');

:root {
  --bg:        #09080a;
  --surface:   #110f12;
  --surface2:  #1a1620;
  --border:    rgba(212,175,55,0.10);
  --border-hi: rgba(212,175,55,0.35);
  --accent:    #d4af37;
  --accent2:   #f0c93a;
  --accent3:   #b8860b;
  --gold:      #d4af37;
  --success:   #a3c97a;
  --danger:    #e07070;
  --text:      #f5f0e8;
  --muted:     rgba(245,240,232,0.40);
  --mono:      'DM Mono', monospace;
  --display:   'Bebas Neue', sans-serif;
  --body:      'Outfit', sans-serif;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--body);
}

[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed; inset: 0;
    background-image:
        linear-gradient(rgba(212,175,55,0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(212,175,55,0.04) 1px, transparent 1px);
    background-size: 40px 40px;
    animation: gridmove 20s linear infinite;
    pointer-events: none; z-index: 0;
}
[data-testid="stAppViewContainer"]::after {
    content: '';
    position: fixed; inset: 0;
    background:
        radial-gradient(ellipse 70% 50% at 15% 5%,  rgba(139,92,246,0.12) 0%, transparent 55%),
        radial-gradient(ellipse 50% 40% at 85% 85%, rgba(6,182,212,0.10) 0%, transparent 50%),
        radial-gradient(ellipse 40% 30% at 50% 50%, rgba(59,130,246,0.05) 0%, transparent 60%);
    pointer-events: none; z-index: 0;
}
@keyframes gridmove {
    0%   { transform: translateY(0); }
    100% { transform: translateY(40px); }
}

#MainMenu, footer, header { visibility: hidden !important; }
[data-testid="stToolbar"] { display: none !important; }
.block-container { padding: 0 1.5rem 4rem !important; max-width: 820px !important; position: relative; z-index: 1; }

::-webkit-scrollbar { width: 3px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--accent); border-radius: 99px; }

/* ── TOP NAV ── */
.topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 1.4rem 0 1rem;
    border-bottom: 1px solid var(--border); margin-bottom: 0;
}
.topbar-logo { display: flex; align-items: center; gap: 0.7rem; }
.topbar-hex {
    width: 34px; height: 34px;
    background: linear-gradient(135deg, #b8860b, #d4af37, #f0c93a);
    clip-path: polygon(50% 0%,100% 25%,100% 75%,50% 100%,0% 75%,0% 25%);
    display: flex; align-items: center; justify-content: center;
    font-size: 0.7rem; color: white; font-weight: 900;
    animation: hexspin 6s ease-in-out infinite;
}
@keyframes hexspin {
    0%,100% { filter: drop-shadow(0 0 6px rgba(212,175,55,0.8)); }
    50%      { filter: drop-shadow(0 0 14px rgba(240,201,58,0.9)); }
}
.topbar-name {
    font-family: var(--display); font-size: 1.4rem; letter-spacing: 0.1em;
    background: linear-gradient(90deg, var(--text), var(--accent2));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.topbar-pills { display: flex; gap: 0.5rem; }
.topbar-pill {
    font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.08em;
    padding: 0.28rem 0.7rem; border-radius: 99px;
    border: 1px solid var(--border); color: var(--muted);
    background: rgba(255,255,255,0.03);
}
.topbar-pill.live {
    border-color: rgba(212,175,55,0.45); color: var(--accent2);
    background: rgba(212,175,55,0.07);
    animation: pulse-gold 2s ease-in-out infinite;
}
@keyframes pulse-gold {
    0%,100% { box-shadow: 0 0 0 0 rgba(212,175,55,0.35); }
    50%      { box-shadow: 0 0 0 5px rgba(212,175,55,0); }
}

/* ── HERO ── */
.hero { padding: 4rem 0 3rem; position: relative; }
.hero-kicker {
    font-family: var(--mono); font-size: 0.62rem; letter-spacing: 0.3em;
    text-transform: uppercase; color: var(--accent2); margin-bottom: 1.2rem;
    display: flex; align-items: center; gap: 0.6rem;
}
.hero-kicker::before, .hero-kicker::after {
    content: ''; display: block; height: 1px; width: 28px;
    background: var(--accent2); opacity: 0.5;
}
.hero-title { font-family: var(--display); font-size: clamp(3.8rem, 9vw, 6.5rem); line-height: 0.92; letter-spacing: 0.03em; margin-bottom: 1.4rem; }
.hero-title-line1 { display: block; color: var(--text); }
.hero-title-line2 {
    display: block;
    background: linear-gradient(90deg, var(--accent) 0%, var(--accent2) 40%, var(--accent3) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    background-size: 200% auto; animation: shimmer 4s linear infinite;
}
@keyframes shimmer { 0% { background-position: 0% center; } 100% { background-position: 200% center; } }
.hero-desc { font-size: 1rem; color: var(--muted); font-weight: 300; line-height: 1.7; max-width: 520px; margin-bottom: 2rem; }
.hero-stats { display: flex; gap: 2rem; flex-wrap: wrap; }
.stat-item { display: flex; flex-direction: column; gap: 0.2rem; }
.stat-value { font-family: var(--display); font-size: 1.8rem; letter-spacing: 0.05em; color: var(--text); line-height: 1; }
.stat-label { font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.15em; text-transform: uppercase; color: var(--muted); }
.telugu-float {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    overflow: hidden;
}
.telugu-float span {
    position: absolute;
    font-family: 'Noto Sans Telugu', sans-serif;
    color: var(--accent);
    opacity: 0;
    animation: floatchar linear infinite;
    user-select: none;
    line-height: 1;
    will-change: transform, opacity;
}
.telugu-float span:nth-child(1)  { font-size:2.4rem; left:4%;   bottom:-10%; animation-duration:14s;  animation-delay:0s;    }
.telugu-float span:nth-child(2)  { font-size:1.6rem; left:12%;  bottom:-10%; animation-duration:18s;  animation-delay:2.5s;  }
.telugu-float span:nth-child(3)  { font-size:3rem;   left:22%;  bottom:-10%; animation-duration:12s;  animation-delay:5s;    }
.telugu-float span:nth-child(4)  { font-size:1.4rem; left:33%;  bottom:-10%; animation-duration:20s;  animation-delay:1s;    }
.telugu-float span:nth-child(5)  { font-size:2rem;   left:44%;  bottom:-10%; animation-duration:15s;  animation-delay:7s;    }
.telugu-float span:nth-child(6)  { font-size:1.8rem; left:54%;  bottom:-10%; animation-duration:17s;  animation-delay:3.5s;  }
.telugu-float span:nth-child(7)  { font-size:2.6rem; left:63%;  bottom:-10%; animation-duration:13s;  animation-delay:9s;    }
.telugu-float span:nth-child(8)  { font-size:1.5rem; left:73%;  bottom:-10%; animation-duration:19s;  animation-delay:0.8s;  }
.telugu-float span:nth-child(9)  { font-size:2.2rem; left:82%;  bottom:-10%; animation-duration:11s;  animation-delay:4.5s;  }
.telugu-float span:nth-child(10) { font-size:1.7rem; left:91%;  bottom:-10%; animation-duration:16s;  animation-delay:6.5s;  }
.telugu-float span:nth-child(11) { font-size:2rem;   left:8%;   bottom:-10%; animation-duration:22s;  animation-delay:11s;   }
.telugu-float span:nth-child(12) { font-size:1.5rem; left:28%;  bottom:-10%; animation-duration:13s;  animation-delay:8s;    }
.telugu-float span:nth-child(13) { font-size:2.8rem; left:48%;  bottom:-10%; animation-duration:18s;  animation-delay:13s;   }
.telugu-float span:nth-child(14) { font-size:1.6rem; left:68%;  bottom:-10%; animation-duration:15s;  animation-delay:3s;    }
.telugu-float span:nth-child(15) { font-size:2.2rem; left:86%;  bottom:-10%; animation-duration:20s;  animation-delay:10s;   }
@keyframes floatchar {
    0%   { transform: translateY(0)      rotate(-6deg) scale(0.9); opacity: 0;    }
    8%   { opacity: 0.13; }
    40%  { opacity: 0.09; transform: translateY(-40vh) rotate(0deg)   scale(1);   }
    80%  { opacity: 0.06; transform: translateY(-80vh) rotate(6deg)   scale(1.05);}
    100% { transform: translateY(-110vh) rotate(10deg) scale(0.95);   opacity: 0; }
}

/* ── TABS ── */
[data-testid="stTabs"] { position: relative; z-index: 1; margin-top: 1rem; }
[data-testid="stTabs"] > div:first-child {
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
    background: transparent !important;
}
button[data-baseweb="tab"] {
    font-family: var(--mono) !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    padding: 0.7rem 1.4rem !important;
    border-radius: 0 !important;
    transition: all 0.2s !important;
}
button[data-baseweb="tab"]:hover { color: var(--text) !important; }
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}
[data-testid="stTabsContent"] { padding-top: 1.5rem !important; }

/* ── UPLOAD PANEL ── */
.upload-panel {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 2rem; margin: 1rem 0;
    position: relative; overflow: hidden;
}
.upload-panel::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--accent3), var(--accent), transparent);
    animation: scanline 3s ease-in-out infinite;
}
@keyframes scanline { 0%,100% { opacity: 0.4; } 50% { opacity: 1; } }
.upload-panel-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 1.2rem; }
.upload-panel-title { font-family: var(--mono); font-size: 0.65rem; letter-spacing: 0.2em; text-transform: uppercase; color: var(--muted); }
.upload-panel-tag {
    font-family: var(--mono); font-size: 0.55rem; letter-spacing: 0.1em;
    padding: 0.2rem 0.6rem; border-radius: 4px;
    background: rgba(212,175,55,0.08); border: 1px solid rgba(212,175,55,0.28); color: var(--accent);
}

[data-testid="stFileUploader"] > div { background: transparent !important; }
[data-testid="stFileUploader"] section {
    background: rgba(255,255,255,0.02) !important;
    border: 1.5px dashed rgba(212,175,55,0.28) !important;
    border-radius: 14px !important; padding: 2.5rem 2rem !important;
    transition: all 0.25s ease !important;
}
[data-testid="stFileUploader"] section:hover {
    border-color: rgba(212,175,55,0.55) !important;
    background: rgba(212,175,55,0.03) !important;
    box-shadow: 0 0 30px rgba(212,175,55,0.06) inset !important;
}
[data-testid="stFileUploader"] section > div > div > p {
    color: var(--muted) !important; font-family: var(--mono) !important;
    font-size: 0.72rem !important; letter-spacing: 0.05em !important;
}
[data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, #b8860b 0%, #d4af37 50%, #f0c93a 100%) !important;
    color: #09080a !important; border: none !important; border-radius: 8px !important;
    font-family: var(--body) !important; font-weight: 700 !important;
    font-size: 0.82rem !important; letter-spacing: 0.03em !important;
    box-shadow: 0 4px 20px rgba(212,175,55,0.25) !important;
}



/* Streamlit button overrides */
[data-testid="stButton"] button {
    font-family: var(--mono) !important; font-size: 0.65rem !important;
    letter-spacing: 0.1em !important; text-transform: uppercase !important;
    border-radius: 8px !important; transition: all 0.2s !important;
}
[data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(135deg, var(--accent3), var(--accent)) !important;
    border: none !important; color: white !important;
    box-shadow: 0 4px 20px rgba(59,130,246,0.3) !important;
}
[data-testid="stButton"] button[kind="secondary"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid var(--border) !important;
    color: var(--muted) !important;
}

/* ── SCANNING ── */
.scan-container {
    background: var(--surface); border: 1px solid var(--border-hi);
    border-radius: 14px; padding: 1.2rem 1.5rem; margin: 1.5rem 0;
    position: relative; overflow: hidden;
}
.scan-label {
    font-family: var(--mono); font-size: 0.6rem; letter-spacing: 0.2em;
    text-transform: uppercase; color: var(--accent2); margin-bottom: 0.8rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.scan-dot { width: 5px; height: 5px; border-radius: 50%; background: var(--accent2); animation: blink 1s ease-in-out infinite; }
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.2} }
.scan-track { width: 100%; height: 2px; background: rgba(255,255,255,0.05); border-radius: 99px; overflow: hidden; margin-bottom: 0.6rem; }
.scan-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--accent3), var(--accent), var(--accent2));
    border-radius: 99px; animation: scan-anim 1.2s ease-in-out infinite;
}
@keyframes scan-anim {
    0%   { width: 0%;  margin-left: 0; }
    50%  { width: 60%; margin-left: 20%; }
    100% { width: 0%;  margin-left: 100%; }
}
.scan-steps { display: flex; gap: 1.5rem; }
.scan-step { font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.08em; color: rgba(240,244,255,0.2); }
.scan-step.active { color: var(--accent2); }

/* ── RESULT ── */
.result-wrapper { margin: 1.5rem 0; display: grid; grid-template-columns: 1fr 280px; gap: 1rem; align-items: start; }
.result-main {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 2.5rem 2rem; position: relative; overflow: hidden;
}
.result-main::before {
    content: ''; position: absolute; inset: 0;
    background: linear-gradient(135deg, rgba(139,92,246,0.06) 0%, rgba(59,130,246,0.04) 50%, rgba(6,182,212,0.06) 100%);
    pointer-events: none;
}
.result-main::after {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, #b8860b, #d4af37, #f0c93a);
}
.result-eyebrow { font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.25em; text-transform: uppercase; color: var(--muted); margin-bottom: 0.5rem; }
.result-char {
    font-family: var(--display); font-size: clamp(4rem, 12vw, 7rem); line-height: 1; letter-spacing: 0.04em;
    background: linear-gradient(135deg, #fff 0%, var(--accent2) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    margin-bottom: 0.3rem; position: relative; z-index: 1;
}
.result-char-glow {
    position: absolute; font-family: var(--display); font-size: clamp(4rem, 12vw, 7rem);
    line-height: 1; top: 2.5rem; left: 2rem; color: var(--accent2);
    opacity: 0.06; filter: blur(12px); pointer-events: none; z-index: 0; letter-spacing: 0.04em;
}
.result-category-tag {
    display: inline-flex; align-items: center; gap: 0.4rem;
    font-family: var(--mono); font-size: 0.62rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: var(--accent); background: rgba(59,130,246,0.08);
    border: 1px solid rgba(59,130,246,0.2); border-radius: 6px;
    padding: 0.3rem 0.7rem; margin-bottom: 1.8rem;
}
.conf-header { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.4rem; }
.conf-label { font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.15em; text-transform: uppercase; color: var(--muted); }
.conf-pct { font-family: var(--display); font-size: 1.6rem; letter-spacing: 0.05em; line-height: 1; }
.conf-bar-track { width: 100%; height: 4px; background: rgba(255,255,255,0.05); border-radius: 99px; overflow: hidden; }
.conf-bar-fill { height: 100%; border-radius: 99px; }
.result-side { display: flex; flex-direction: column; gap: 1rem; }
.side-card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 1.2rem; }
.side-card-title { font-family: var(--mono); font-size: 0.55rem; letter-spacing: 0.2em; text-transform: uppercase; color: var(--muted); margin-bottom: 1rem; padding-bottom: 0.6rem; border-bottom: 1px solid var(--border); }
.pred-item { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.7rem; }
.pred-num { font-family: var(--mono); font-size: 0.55rem; color: rgba(240,244,255,0.2); width: 14px; flex-shrink: 0; text-align: right; }
.pred-label { font-size: 0.78rem; font-weight: 500; color: var(--text); min-width: 52px; flex-shrink: 0; }
.pred-track { flex: 1; height: 3px; background: rgba(255,255,255,0.05); border-radius: 99px; overflow: hidden; }
.pred-fill { height: 100%; border-radius: 99px; }
.pred-val { font-family: var(--mono); font-size: 0.58rem; color: var(--muted); min-width: 34px; text-align: right; flex-shrink: 0; }
.info-row { display: flex; justify-content: space-between; align-items: center; padding: 0.45rem 0; border-bottom: 1px solid rgba(255,255,255,0.04); }
.info-row:last-child { border-bottom: none; }
.info-key { font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.08em; color: var(--muted); }
.info-val { font-family: var(--mono); font-size: 0.6rem; font-weight: 500; color: var(--text); }

/* ── STATUS BAR ── */
.statusbar {
    display: flex; align-items: center; justify-content: space-between;
    margin-top: 2rem; padding: 0.8rem 1.2rem;
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
}
.status-left { display: flex; align-items: center; gap: 1.2rem; }
.status-item { display: flex; align-items: center; gap: 0.35rem; font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.06em; color: var(--muted); }
.status-dot { width: 5px; height: 5px; border-radius: 50%; flex-shrink: 0; }

/* ── EMPTY STATE ── */
.empty-state { text-align: center; padding: 5rem 0 4rem; position: relative; }
.empty-icon { font-size: 3rem; margin-bottom: 1.2rem; display: block; }
.empty-title { font-family: var(--display); font-size: 2rem; letter-spacing: 0.08em; color: rgba(240,244,255,0.12); margin-bottom: 0.5rem; }
.empty-sub { font-family: var(--mono); font-size: 0.65rem; letter-spacing: 0.15em; text-transform: uppercase; color: rgba(240,244,255,0.12); }

[data-testid="stImage"] img { border-radius: 8px !important; width: 100% !important; }
[data-testid="stSuccess"] {
    background: rgba(16,185,129,0.07) !important; border: 1px solid rgba(16,185,129,0.2) !important;
    border-radius: 10px !important; color: var(--success) !important;
    font-family: var(--mono) !important; font-size: 0.8rem !important;
}
[data-testid="stMarkdownContainer"] p { font-family: var(--body) !important; color: var(--muted) !important; font-size: 0.85rem !important; }
</style>
""", unsafe_allow_html=True)


# ── HELPER: render results (shared between tabs) ─────────────────
def render_result(prediction, le, confidence, character, source_label="Upload"):
    preds_flat = prediction[0]
    top5_idx   = np.argsort(preds_flat)[::-1][:5]
    bar_colors = ["#3b82f6","#6366f1","#8b5cf6","#a78bfa","#c4b5fd"]

    parts     = character.split("_", 1)
    category  = parts[0].capitalize() if len(parts) > 1 else "Character"
    char_name = parts[1] if len(parts) > 1 else character

    if confidence >= 75:
        conf_color = "#10b981"; conf_grade = "HIGH"
    elif confidence >= 45:
        conf_color = "#f59e0b"; conf_grade = "MEDIUM"
    else:
        conf_color = "#ef4444"; conf_grade = "LOW"

    # Build pred rows
    pred_rows_html = ""
    for i, idx in enumerate(top5_idx):
        lbl   = le.inverse_transform([idx])[0]
        disp  = lbl.split("_", 1)[1] if "_" in lbl else lbl
        pct   = preds_flat[idx] * 100
        bar_w = min(pct / max(preds_flat[top5_idx[0]] * 100, 1e-9) * 100, 100)
        pred_rows_html += (
            '<div class="pred-item">'
            f'<span class="pred-num">#{i+1}</span>'
            f'<span class="pred-label">{disp}</span>'
            '<div class="pred-track">'
            f'<div class="pred-fill" style="width:{bar_w:.0f}%;background:{bar_colors[i]};"></div>'
            '</div>'
            f'<span class="pred-val">{pct:.1f}%</span>'
            '</div>'
        )

    st.markdown(
        f'<div class="result-wrapper">'
        f'<div class="result-main">'
        f'<div class="result-eyebrow">Predicted Character</div>'
        f'<div class="result-char-glow">{char_name}</div>'
        f'<div class="result-char">{char_name}</div>'
        f'<div class="result-category-tag">&#x2B21; {category}</div>'
        f'<div class="conf-section">'
        f'<div class="conf-header">'
        f'<span class="conf-label">Confidence Score</span>'
        f'<span class="conf-pct" style="color:{conf_color};">{confidence:.1f}%</span>'
        f'</div>'
        f'<div class="conf-bar-track">'
        f'<div class="conf-bar-fill" style="width:{confidence:.1f}%;background:linear-gradient(90deg,#3b82f6,{conf_color});"></div>'
        f'</div></div></div>'
        f'<div class="result-side">'
        f'<div class="side-card">'
        f'<div class="side-card-title">Top Predictions</div>'
        + pred_rows_html +
        f'</div>'
        f'<div class="side-card">'
        f'<div class="side-card-title">Model Info</div>'
        f'<div class="info-row"><span class="info-key">Source</span><span class="info-val">{source_label}</span></div>'
        f'<div class="info-row"><span class="info-key">Architecture</span><span class="info-val">CNN</span></div>'
        f'<div class="info-row"><span class="info-key">Input Shape</span><span class="info-val">64x64x1</span></div>'
        f'<div class="info-row"><span class="info-key">Classes</span><span class="info-val">{len(le.classes_)}</span></div>'
        f'<div class="info-row"><span class="info-key">Category</span><span class="info-val">{category}</span></div>'
        f'<div class="info-row"><span class="info-key">Confidence</span><span class="info-val" style="color:{conf_color};">{conf_grade}</span></div>'
        f'</div></div></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="statusbar">'
        f'<div class="status-left">'
        f'<div class="status-item"><span class="status-dot" style="background:{conf_color};box-shadow:0 0 6px {conf_color};"></span>{conf_grade} CONFIDENCE</div>'
        f'<div class="status-item"><span class="status-dot" style="background:#3b82f6;"></span>{category.upper()}</div>'
        f'<div class="status-item"><span class="status-dot" style="background:#6366f1;"></span>OTSU BINARIZED</div>'
        f'</div>'
        f'<div class="status-item"><span class="status-dot" style="background:#10b981;box-shadow:0 0 6px #10b981;"></span>MODEL READY</div>'
        f'</div>',
        unsafe_allow_html=True
    )


# ── LOAD MODEL ───────────────────────────────────────────────────
model = load_model("../model/best_model.keras")
with open("../model/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# ── TOP NAV ──────────────────────────────────────────────────────
st.markdown("""
<div class="topbar">
  <div class="topbar-logo">
    <div class="topbar-hex">అ</div>
    <span class="topbar-name">AKSHARADRISHTI</span>
  </div>
  <div class="topbar-pills">
    <div class="topbar-pill live">● LIVE</div>
    <div class="topbar-pill">CNN v1.0</div>
    <div class="topbar-pill">Telugu OCR</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── HERO ─────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <div class="telugu-float">
    <span>అ</span><span>క</span><span>గ</span><span>చ</span>
    <span>జ</span><span>ట</span><span>న</span><span>ప</span>
    <span>మ</span><span>వ</span><span>ర</span><span>స</span>
    <span>హ</span><span>ళ</span><span>ఞ</span>
  </div>
  <div class="hero-kicker">AI-Powered · Real-Time · Neural Recognition</div>
  <div class="hero-title">
    <span class="hero-title-line1">TELUGU</span>
    <span class="hero-title-line2">CHARACTER OCR</span>
  </div>
  <p class="hero-desc">
    Deep learning model trained on 291,747 handwritten Telugu characters
    across 390+ classes — vowels, consonants, conjuncts &amp; subscripts.
  </p>
  <div class="hero-stats">
    <div class="stat-item"><span class="stat-value">291K</span><span class="stat-label">Training Images</span></div>
    <div class="stat-item"><span class="stat-value">390+</span><span class="stat-label">Character Classes</span></div>
    <div class="stat-item"><span class="stat-value">64²</span><span class="stat-label">Input Resolution</span></div>
    <div class="stat-item"><span class="stat-value">{len(le.classes_)}</span><span class="stat-label">Total Classes</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── TABS ─────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════
#  UPLOAD
# ════════════════════════════════════════════════════════════════
if True:
    st.markdown("""
    <div class="upload-panel">
      <div class="upload-panel-header">
        <span class="upload-panel-title">Input · Character Image</span>
        <span class="upload-panel-tag">PNG · JPG · JPEG</span>
      </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload a Telugu handwritten character",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed"
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is not None:
        # ── ORIGINAL CORE LOGIC ──────────────────────────────────
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", width=200)
        processed_image = preprocess_image(image)
        prediction = model.predict(processed_image)
        predicted_class = np.argmax(prediction)
        character = le.inverse_transform([predicted_class])[0]
        confidence = np.max(prediction) * 100
        # ─────────────────────────────────────────────────────────

        scan_ph = st.empty()
        scan_ph.markdown("""
        <div class="scan-container">
          <div class="scan-label"><span class="scan-dot"></span>Neural Processing</div>
          <div class="scan-track"><div class="scan-fill"></div></div>
          <div class="scan-steps">
            <span class="scan-step active">Preprocessing</span>
            <span class="scan-step active">Feature Extraction</span>
            <span class="scan-step active">Classification</span>
            <span class="scan-step active">Decoding</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
        time.sleep(0.9)
        scan_ph.empty()

        st.image(processed_image.reshape(64, 64), caption="Preprocessed Image")
        st.success(f"Predicted Character: {character}")
        st.write(f"Confidence: {confidence:.2f}%")

        render_result(prediction, le, confidence, character, source_label="Upload")

    else:
        st.markdown("""
        <div class="empty-state">
          <span class="empty-icon">⬡</span>
          <div class="empty-title">AWAITING INPUT</div>
          <div class="empty-sub">Upload a handwritten Telugu character to begin</div>
        </div>
        """, unsafe_allow_html=True)