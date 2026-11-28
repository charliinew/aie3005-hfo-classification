# Generates the landscape pipeline diagram (SVG) used in the proposal (Figure 1).
# Run from the docs/ folder:  python3 make_diagram.py
PAL = {  # stroke, fill
    "input":  ("#0f766e", "#e3f4f1"),
    "pre":    ("#0e7490", "#e0f2f8"),
    "base":   ("#b45309", "#fdf0dc"),
    "model":  ("#4338ca", "#ebe9fc"),
    "emb":    ("#a21caf", "#f9e8fb"),
    "dec":    ("#be123c", "#fde8ec"),
    "eval":   ("#15803d", "#e6f5ea"),
    "opt":    ("#6b7280", "#f5f5f5"),
}
o = []

def box(x, y, w, h, kind, title, lines, dash=False):
    s, f = PAL[kind]
    d = ' stroke-dasharray="7 5"' if dash else ''
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{f}" stroke="{s}" stroke-width="2.6"{d}/>')
    o.append(f'<text x="{x+w/2}" y="{y+32}" text-anchor="middle" font-size="20" font-weight="700" fill="{s}">{title}</text>')
    for i, l in enumerate(lines):
        o.append(f'<text x="{x+w/2}" y="{y+60+i*23}" text-anchor="middle" font-size="15" fill="#333">{l}</text>')

def head(x, w, text, kind):
    s, _ = PAL[kind]
    o.append(f'<text x="{x+w/2}" y="32" text-anchor="middle" font-size="14.5" font-weight="700" letter-spacing="1.2" fill="{s}">{text}</text>')
    o.append(f'<line x1="{x}" y1="40" x2="{x+w}" y2="40" stroke="{s}" stroke-width="3"/>')

def arr(pts):
    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
    o.append(f'<path d="{d}" fill="none" stroke="#444" stroke-width="2.4" marker-end="url(#a)"/>')

X = [15, 250, 505, 805, 1000]   # column x: input, pre-processing, models, embedding, decision
W = [195, 210, 260, 160, 170]   # column widths

head(X[0], W[0], "INPUT", "input")
head(X[1], W[1], "PRE-PROCESSING", "pre")
head(X[2], W[2], "MODELS", "model")
head(X[3], W[3], "EMBEDDING", "emb")
head(X[4], W[4], "DECISION", "dec")

# models column: three rows
MH = 120
M1, M2, M3 = 75, 235, 395                 # CNN 1D, CNN 2D, baseline (top y)
# main row (candidate, pre-processing, decision), centred on CNN 2D
CH = 148
CY = M2 + MH / 2 - CH / 2
mid = CY + CH / 2
# embedding, centred between CNN 1D and CNN 2D
EH = 150
EY = (M1 + MH / 2 + mid) / 2 - EH / 2
emid = EY + EH / 2

box(X[0], CY, W[0], CH, "input", "Candidate", ["UCLA iEEG, 2 kHz", "one channel", "STE / MNI / Hilbert"])
box(X[1], CY, W[1], CH, "pre", "Pre-processing", ["60 Hz notch + harmonics", "band-pass, normalisation", "1 s window centred", "on the candidate"])
box(X[2], M1, W[2], MH, "model", "CNN &#183; 1D", ["input: filtered window", "embedding = penultimate layer"])
box(X[2], M2, W[2], MH, "model", "CNN &#183; 2D", ["input: time-frequency image", "(spectrogram / wavelet)"])
box(X[2], M3, W[2], MH, "base", "Baseline", ["PSD, band-power features", "+ logistic regression"])
box(X[3], EY, W[3], EH, "emb", "Embedding", ["one vector", "per candidate"])
box(X[4], CY, W[4], CH, "dec", "Decision", ["score + threshold", "real HFO: 1", "artefact: 0"])
EVY = M3 + MH + 50
box(X[3], EVY, X[4] + W[4] - X[3], 140, "eval", "Evaluation",
    ["patient-wise train / validation / test", "FAR, FRR, EER, ROC",
     "artefact precision and recall", "comparison of the three models"])
box(X[0], M3 + 40, X[1] + W[1] - X[0], 140, "opt", "Extensions (optional)",
    ["HFO with spike vs. without spike", "autoencoder as an alternative representation",
     "metric learning, self-supervised encoder", "spike detection on Falach data (separate)"], dash=True)

# candidate -> pre-processing
arr([(X[0] + W[0], mid), (X[1], mid)])
# pre-processing -> three models
px = X[1] + W[1]
sx = px + 22
for y in (M1 + MH / 2, M3 + MH / 2):
    arr([(px, mid), (sx, mid), (sx, y), (X[2], y)])
arr([(px, mid), (X[2], mid)])
# CNNs -> embedding
mx = X[2] + W[2]
jx = mx + 22
arr([(mx, M1 + MH / 2), (jx, M1 + MH / 2), (jx, emid - 25), (X[3], emid - 25)])
arr([(mx, M2 + MH / 2), (jx, M2 + MH / 2), (jx, emid + 25), (X[3], emid + 25)])
# embedding -> decision, baseline -> decision (direct)
dx = X[3] + W[3] + 18
arr([(X[3] + W[3], emid), (dx, emid), (dx, mid - 30), (X[4], mid - 30)])
arr([(mx, M3 + MH / 2), (dx, M3 + MH / 2), (dx, mid + 30), (X[4], mid + 30)])
# decision -> evaluation
arr([(X[4] + W[4] / 2, CY + CH), (X[4] + W[4] / 2, EVY)])

VW, VH = 1185, EVY + 160
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VW} {VH}" font-family="Helvetica,Arial,sans-serif">'
       '<defs><marker id="a" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">'
       '<polygon points="0 0,10 4,0 8" fill="#444"/></marker></defs>'
       f'<rect width="{VW}" height="{VH}" fill="white"/>' + "".join(o) + '</svg>')
open("pipeline.svg", "w").write(svg)
