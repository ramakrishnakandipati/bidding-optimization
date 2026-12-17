"""Render the README architecture / flow diagrams with Graphviz (PNG, so they show in any Markdown viewer).

Usage: python scripts/render_diagrams.py        (needs the `dot` executable; metrics are read from output/metrics)
Sources are written next to the images as docs/diagrams/*.dot.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "diagrams"
M = ROOT / "output" / "metrics"
OUT.mkdir(parents=True, exist_ok=True)


def jl(name):
    p = M / name
    return json.loads(p.read_text()) if p.exists() else {}


EV, TM, DS, AB, LAT = jl("evaluation.json"), jl("teacher_metrics.json"), jl("data_summary.json"), jl("auction_benchmark.json"), jl("api_latency.json")
PID = AB.get("results", {}).get("shaded_pid", {})
NAIVE = AB.get("results", {}).get("naive_cpi", {})

HEAD = '''digraph G {{
  graph [fontname="Arial", fontsize=13, bgcolor="white", pad=0.3, nodesep=0.35, ranksep=0.55, {extra}];
  node  [fontname="Arial", fontsize=12, shape=box, style="rounded,filled", fillcolor="#F2F0FB", color="#6C4DF6", penwidth=1.4, margin="0.16,0.09"];
  edge  [fontname="Arial", fontsize=10.5, color="#5E5A78", arrowsize=0.8];
'''
V, G, A, B, R, GR = "#6C4DF6", "#129A68", "#E09A1A", "#2D7FD3", "#D6453D", "#8A87A0"


def dot_render(name, body, extra="rankdir=TB"):
    src = HEAD.format(extra=extra) + body + "\n}\n"
    (OUT / f"{name}.dot").write_text(src)
    subprocess.run(["dot", "-Tpng", "-Gdpi=170", str(OUT / f"{name}.dot"), "-o", str(OUT / f"{name}.png")], check=True)
    print("rendered", name)


def cluster(cid, label, color, fill, body):
    return f'  subgraph cluster_{cid} {{ label="{label}"; labeljust=l; fontcolor="{color}"; fontsize=13; style="rounded,filled"; color="{color}"; fillcolor="{fill}"; penwidth=1.6;\n{body}\n  }}\n'


def n(i, label, color=V, fill="white", extra=""):
    return f'    {i} [label="{label}", color="{color}", fillcolor="{fill}" {extra}];\n'


# ---------------------------------------------------------------- 1. system architecture
def architecture():
    def row(ids):
        return "    { rank=same; " + "; ".join(ids) + "; }\n"
    b = ""
    b += cluster("data", "1  Data layer  (output/data, parquet)", V, "#F7F6FD",
                 n("gen", "synthetic_generator.py\\n150k impressions + auction log") + n("imp", "impressions.parquet\\ncontext, our bid, win flag", GR) + n("mmp", "mmp_postbacks.parquet\\nD7 / D30 revenue", GR) + n("tel", "d0d1_telemetry.parquet\\nearly behaviour (training only)", GR) +
                 "    gen -> imp; gen -> mmp; gen -> tel;\n" + row(["imp", "mmp", "tel"]))
    b += cluster("train", "2  Offline training pipeline  (train_pipeline.py, GPU)", V, "#F7F6FD",
                 n("teach", "Teacher\\nGPU XGBoost", V, "#EFEAFF") + n("stu", "Student\\nDCNv2 + PLE, ESMM + ZILLN", V, "#EFEAFF") + n("shd", "Survival shader\\ncensored log-normal", V, "#EFEAFF") + n("cal", "Calibrators\\nisotonic / Platt / power", V, "#EFEAFF") +
                 "    teach -> stu [label=\"pseudo-labels\"];\n" + row(["teach", "stu", "shd", "cal"]))
    b += cluster("art", "3  Artifacts  (output/models)", A, "#FDF6E6",
                 n("a1", "student_dcnv2_ple.pt", A) + n("a2", "bid_shader.pt", A) + n("a3", "teacher_xgb_*.json", A) + n("a4", "encoder.json, calibrators.json", A) + row(["a1", "a2", "a3", "a4"]))
    b += cluster("serve", "4  Serving layer  (Flask + waitress, keep-alive)", G, "#EAF7F1",
                 n("api", "flask_app.py\\nPydantic v2, Swagger /apidocs/", G) + n("eng", "UAEngine\\nFP16 + CUDA-graph replay:\\nencode, student + shader, calibrate,\\nE[V], shading", G, "#DDF3EA") + n("live", "LiveMultipliers\\n/v1/calibrate", G) +
                 "    api -> eng; eng -> live [dir=back];\n" + row(["api", "eng", "live"]))
    b += cluster("cli", "5  Consumers", B, "#EAF2FB",
                 n("dsp", "Exchange / DSP\\nPOST /v1/bid", B) + n("ui", "Streamlit command center\\n6 tabs", B) + n("ver", "verify_e2e.py\\nREST, latency, Playwright", B) + row(["dsp", "ui", "ver"]))
    b += '  imp -> teach [ltail=cluster_data, lhead=cluster_train, label="  features, labels"];\n'
    b += '  stu -> a1 [ltail=cluster_train, lhead=cluster_art, label="  save"];\n'
    b += '  a1 -> api [ltail=cluster_art, lhead=cluster_serve, label="  load once"];\n'
    b += '  api -> dsp [ltail=cluster_serve, lhead=cluster_cli, dir=both, label="  HTTP / JSON"];\n'
    b += '  run [label="run_all.py: generate, train, serve, verify, README", color="#5E5A78", fillcolor="#EEEEF4"]; run -> gen [style=dotted, arrowhead=none];\n'
    dot_render("architecture", b, "rankdir=TB, compound=true, ranksep=0.7, nodesep=0.3")


# ---------------------------------------------------------------- 2. training flow
def training_flow():
    T30 = TM.get("d30", {})
    b = ""
    b += '  s0 [label="Generate  150k impressions + MMP + D0/D1", fillcolor="#EFEAFF"];\n'
    b += '  split [label="Time-ordered split  (train 70% / val 10% / test 20%)\\nmature if event day < 60 of the 90-day horizon", fillcolor="#EFEAFF"];\n'
    b += '  mat [label="Mature cohorts\\ntrue D30 label", color="%s", fillcolor="#EAF7F1"]; imm [label="Immature cohorts (D1-D29)\\nD30 not yet observed", color="%s", fillcolor="#FDF6E6"];\n' % (G, A)
    b += f'  t [label="Teacher (GPU XGBoost)\\nimpression + D0/D1 telemetry\\nD30 R2 {T30.get("r2_raw", 0):.2f} | payer AUC {T30.get("payer_auc", 0):.2f}", fillcolor="#EFEAFF"];\n'
    b += f'  pl [label="Pseudo-labels\\n{TM.get("n_pseudo_labelled", 0):,} installers", color="{A}", fillcolor="#FDF6E6"];\n'
    b += f'  st [label="Student (impression features only)\\nESMM + ZILLN + IAA loss, EMA 0.97\\npIPM AUC {EV.get("pipm_raw", {}).get("auc", 0):.3f} | pLTV Gini {EV.get("ltv_all", {}).get("gini_d30", 0):.2f}", fillcolor="#EFEAFF"];\n'
    b += f'  sh [label="Survival shader\\nwon rows: density, lost rows: survival\\nwin AUC {EV.get("shader", {}).get("win_auc", 0):.3f}", fillcolor="#EFEAFF"];\n'
    b += f'  ca [label="Calibrators (validation split)\\npIPM ECE {EV.get("pipm_raw", {}).get("ece", 0):.4f} to {EV.get("pipm_calibrated", {}).get("ece", 0):.4f}", fillcolor="#EFEAFF"];\n'
    b += '  ev [label="Evaluation: ranking, calibration, auction simulation, budget sweep, 12 plots", color="#8A87A0"]; out [label="Artifacts + metrics + plots", color="%s", fillcolor="#FDF6E6"];\n' % A
    b += '  s0 -> split; split -> mat; split -> imm; mat -> t [label="fit"]; imm -> t [label="predict"]; t -> pl; mat -> st [label="true labels"]; pl -> st [label="soft labels (weight 0.7)"]; split -> sh [label="auction log"]; st -> ca; ca -> ev; sh -> ev; st -> ev; ev -> out;\n'
    b += '  { rank=same; mat; imm; } { rank=same; pl; sh; } { rank=same; st; }\n'
    dot_render("training_flow", b, "rankdir=TB, ranksep=0.45, nodesep=0.5")


# ---------------------------------------------------------------- 3. bid request path
def bid_path():
    L = LAT.get("sequential_inference_ms", {})
    steps = [
        ("1  HTTP request", "POST /v1/bid  {impression, target_roas, pacing_lambda}", B),
        ("2  Validate + encode", "Pydantic v2; FeatureEncoder.transform_records -> int / float tensors", B),
        ("3  Forward pass (one CUDA graph)", "student: pCTR, pCTI, p_pay, mu, sigma, pIAA   |   shader: median clearing price, sigma", G),
        ("4  Calibrate", "pIPM isotonic x live multiplier;  p_pay Platt;  pLTV power-law x live multiplier", G),
        ("5  Expected value", "E[V] = pIPM x pLTV30 x 1000 / target ROAS   (eCPM)", G),
        ("6  Shade", "b* = argmax (E[V] - b) F(b|x)  on a 128-point grid in [floor, E[V]]", G),
        ("7  Pace + floor check", "bid = min(lambda x b*, E[V]);  NO_BID if bid < floor or E[V] <= floor", A),
        ("8  Response", f"BID / NO_BID + pIPM, pLTV D7/D30, E[V], b*, P(win), surplus, latency   (inference p50 {L.get('p50_ms', 0):.2f} ms)", B),
    ]
    b = ""
    for i, (t, d, c) in enumerate(steps):
        b += f'  s{i} [label=<<B>{t}</B><BR/><FONT POINT-SIZE="10.5">{d.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")}</FONT>>, color="{c}", fillcolor="white", width=7.2];\n'
    b += "  " + " -> ".join(f"s{i}" for i in range(len(steps))) + ";\n"
    b += '  s7 -> s0 [style=dashed, constraint=false, label="next request"];\n'
    dot_render("bid_path", b, "rankdir=TB, nodesep=0.2, ranksep=0.28")


# ---------------------------------------------------------------- 4. student architecture
def student_arch():
    b = ""
    b += '  cat [label="9 categorical IDs\\nbundle, creative, device tier, genre,\\nformat, OS, SKAN flag, connection, country", color="%s", fillcolor="#EAF2FB"];\n' % B
    b += '  con [label="4 continuous\\nhour (sin/cos), floor price, ...", color="%s", fillcolor="#EAF2FB"];\n' % B
    b += '  emb [label="Embeddings (16-d each)\\nid dropout 0.05"]; x0 [label="x0 = concat(embeddings, continuous)"];\n'
    b += '  dcn [label="DCNv2\\n3 cross layers  x_{l+1} = x0 * (W x_l + b) + x_l\\n+ deep MLP 256 - 128", fillcolor="#EFEAFF"];\n'
    b += '  ple [label="PLE (2 levels)\\n2 shared + 2 task experts per task\\ngates mix shared and task experts", fillcolor="#EFEAFF"];\n'
    heads = [("h1", "pCTR  (BCE)"), ("h2", "pCTI | click  (BCE on pCTR x pCTI)"), ("h3", "ZILLN D7 / D30\\np_pay, mu, sigma"), ("h4", "pIAA D7 / D30\\nad revenue")]
    for i, t in heads:
        b += f'  {i} [label="{t}", color="{G}", fillcolor="#EAF7F1"];\n'
    b += '  dec [label="decode()\\npIPM = pCTR x pCTI\\npLTV = p_pay exp(mu + sigma^2/2) + pIAA", color="%s", fillcolor="#FDF6E6"];\n' % A
    b += "  cat -> emb -> x0; con -> x0; x0 -> dcn -> ple; ple -> h1; ple -> h2; ple -> h3; ple -> h4; h1 -> dec; h2 -> dec; h3 -> dec; h4 -> dec;\n"
    dot_render("student_architecture", b, "rankdir=TB, ranksep=0.4")


# ---------------------------------------------------------------- 5. end-to-end flow with metrics
def e2e():
    T30 = TM.get("d30", {})
    ex = json.loads((ROOT / "presentation/assets/live_examples.json").read_text()) if (ROOT / "presentation/assets/live_examples.json").exists() else None
    stages = [
        ("0  Data", f"{DS.get('n_impressions', 0):,} impressions\\n{DS.get('n_installers', 0):,} installers\\nwhales {DS.get('whale_share', 0):.2%} = {DS.get('whale_revenue_share', 0):.0%} of D30 revenue", V),
        ("1  Teacher", f"D30 R2 {T30.get('r2_raw', 0):.3f}\\npayer AUC {T30.get('payer_auc', 0):.3f}\\n{TM.get('n_pseudo_labelled', 0):,} pseudo-labels", V),
        ("2  Student", f"pIPM AUC {EV.get('pipm_raw', {}).get('auc', 0):.3f}\\npLTV Gini {EV.get('ltv_all', {}).get('gini_d30', 0):.2f}\\ntop-decile lift {EV.get('ltv_all', {}).get('top_decile_lift', 0):.1f}x", G),
        ("3  Calibration", f"pIPM ECE {EV.get('pipm_calibrated', {}).get('ece', 0):.4f}\\nLTV bias {EV.get('ltv_all_uncalibrated', {}).get('bias_ratio_d30', 0):.2f} -> {EV.get('ltv_all', {}).get('bias_ratio_d30', 0):.2f}", G),
        ("4  Bid shading", f"win AUC {EV.get('shader', {}).get('win_auc', 0):.3f}\\nwin rate {EV.get('shader', {}).get('pred_win_rate', 0):.1%} pred / {EV.get('shader', {}).get('actual_win_rate', 0):.1%} actual", G),
        ("5  Pacing + auction", f"profit ${PID.get('net_profit', 0):,.0f} (ROAS {PID.get('roas_d30', 0):.2f})\\nvs static CPI ${NAIVE.get('net_profit', 0):,.0f}\\nwhale capture {PID.get('whale_capture_rate', 0):.0%}", G),
        ("6  Serving", f"inference p99 {LAT.get('sequential_inference_ms', {}).get('p99_ms', 0):.2f} ms\\nHTTP p99 {LAT.get('sequential_roundtrip_ms', {}).get('p99_ms', 0):.2f} ms\\n{LAT.get('throughput_rps', 0):.0f} req/s", G),
    ]
    b = ""
    for i, (t, m, c) in enumerate(stages):
        b += f'  st{i} [label=<<B>{t}</B><BR/><FONT POINT-SIZE="11.5">{m.replace("->", "&#8594;").replace("\\n", "     |     ")}</FONT>>, color="{c}", fillcolor="{"#EFEAFF" if c == V else "#EAF7F1"}", width=9.5];\n'
    b += "  " + " -> ".join(f"st{i}" for i in range(7)) + ";\n"
    if ex:
        for key, tag, col in (("A", "Example A: Flagship / 4X Strategy / Playable / iOS", G), ("B", "Example B: Budget / Hyper-Casual / Interstitial / Android", GR)):
            t = ex[key]["trace"]
            s2, s3, s4, s5 = t["stage2_student"], t["stage3_calibration"], t["stage4_shading"], t["stage5_pacing"]
            lab = (f"<B>{tag}</B><BR/>pCTR {s2['pCTR']:.1%} x pCTI {s2['pCTI']:.1%} -> pIPM {s3['pIPM_calibrated']:.2%} | pLTV D30 ${s3['pLTV_D30_calibrated']:,.2f}"
                   f"<BR/>E[V] ${s4['expected_value_ecpm']:,.0f} eCPM -> shaded b* ${s4['shaded_bid_ecpm']:,.0f} (P(win) {s4['win_prob_at_shaded']:.0%})"
                   f" -> x lambda {s5['pacing_lambda']:.2f} = final ${s5['final_bid_ecpm']:,.0f} | {s5['decision']}")
            b += f'  ex{key} [label=<{lab.replace("->", "&#8594;")}>, shape=box, style="rounded,filled", color="{col}", fillcolor="white", width=9.5];\n'
        b += "  st6 -> exA [style=invis]; exA -> exB [style=invis];\n"
    dot_render("e2e_flow", b, "rankdir=TB, nodesep=0.3, ranksep=0.5")


def flow_crops():
    """Crop the Streamlit End-to-End Flow screenshot into one panel per stage group for the README."""
    src = ROOT / "output/screenshots/tab0_end_to_end_flow.png"
    if not src.exists():
        return
    im = Image.open(src)
    for name, (a, b) in {"flow_1_overview_data": (120, 1150), "flow_2_teacher_student": (1150, 2360), "flow_3_calibration_shading": (2360, 3350), "flow_4_pacing_serving": (3350, im.height)}.items():
        im.crop((0, a, im.width, min(b, im.height))).save(ROOT / "docs/screenshots" / f"{name}.png")
    print("cropped flow screenshots")


if __name__ == "__main__":
    if not shutil.which("dot"):
        sys.exit("Graphviz `dot` not found on PATH")
    architecture(); training_flow(); bid_path(); student_arch(); e2e(); flow_crops()
