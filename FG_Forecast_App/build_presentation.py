"""Build the project presentation from the course template.

Run:  python build_presentation.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Pt

APP = Path(__file__).parent
PROJECT = APP.parent
TEMPLATE = PROJECT / "Individual-Project-Demo-Results-to-Stakeholders-TEMPLATE.pptx"
OUT = PROJECT / "MAXD5213_Individual_Project_ZULKIFLI_M152510004.pptx"
FIG = APP / "figures"

NAME = "ZULKIFLI BIN MD NASIR"
MATRIC = "M152510004"
EMAIL = "m152510004@student.utem.edu.my"
DATE = "16/12/2026"
GITHUB_URL = "https://github.com/Zulkifli985/streamlitapp"
STREAMLIT_URL = "https://<your-app-name>.streamlit.app  (replace after deploying)"
VIDEO_URL = "https://youtu.be/<your-video-id>  (replace after recording)"
AI_ARCHIVE_URL = "https://aiarchives.org/id/<your-archive-id>"

m = json.loads((APP / "model" / "metrics.json").read_text())
d, lr, s = m["dnn"], m["logistic_regression"], m["split"]
cm = d["confusion"]
base_rate = s["test_fail"] / s["test"]

prs = Presentation(str(TEMPLATE))
slides = list(prs.slides)
NAVY = RGBColor(0x1F, 0x3B, 0x5C)


# ---------------------------------------------------------------- helpers
def body(slide):
    return next(sh for sh in slide.placeholders if sh.placeholder_format.idx == 1)


def set_title(slide, text):
    slide.shapes.title.text_frame.text = text


def set_bullets(shape, items, size=16):
    """items: str | (text, level) | (text, level, bold). '**x**: y' renders x in bold."""
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, it in enumerate(items):
        if isinstance(it, str):
            it = (it, 0)
        text, level = it[0], it[1]
        bold_all = len(it) > 2 and it[2]
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        sz = Pt(size - 2 * level)
        if text.startswith("**") and "**" in text[2:]:
            head, rest = text[2:].split("**", 1)
            r = p.add_run()
            r.text, r.font.bold, r.font.size, r.font.color.rgb = head, True, sz, NAVY
            r = p.add_run()
            r.text, r.font.size = rest, sz
        else:
            r = p.add_run()
            r.text, r.font.size, r.font.bold = text, sz, bold_all
    return tf


def set_footer(slide):
    for sh in slide.placeholders:
        t = sh.placeholder_format.type
        if sh.has_text_frame and "Provide your full name" in sh.text_frame.text:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    r.text = r.text.replace("Provide your full name", NAME)
        if str(t).startswith("DATE"):
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    r.text = DATE


def clone_slide(src):
    """Append a copy of ``src`` (same layout, footer/date/number placeholders included)."""
    new = prs.slides.add_slide(src.slide_layout)
    for sh in list(new.shapes):
        sh._element.getparent().remove(sh._element)
    for sh in src.shapes:
        new.shapes._spTree.insert_element_before(copy.deepcopy(sh._element), "p:extLst")
    return new


def move_after(slide, anchor):
    lst = prs.slides._sldIdLst
    ids = list(lst)
    el = ids[[s.slide_id for s in prs.slides].index(slide.slide_id)]
    lst.remove(el)
    pos = [s.slide_id for s in prs.slides].index(anchor.slide_id)
    lst.insert(pos + 1, el)


def place(shape, left=None, top=None, width=None, height=None):
    """Set geometry explicitly; placeholders inherit geometry, so all four values must be written."""
    l, t, w, h = shape.left, shape.top, shape.width, shape.height
    shape.left, shape.top = Emu(left if left is not None else l), Emu(top if top is not None else t)
    shape.width, shape.height = Emu(width if width is not None else w), Emu(height if height is not None else h)
    return shape


def shrink_body(slide, width_frac=1.0, height=None):
    b = body(slide)
    return place(b, width=int(b.width * width_frac), height=height)


def add_picture(slide, path, left, top, width=None, height=None):
    pic = slide.shapes.add_picture(str(path), Emu(left or 0), Emu(top), width=width and Emu(width), height=height and Emu(height))
    if left is None:
        pic.left = Emu((prs.slide_width - pic.width) // 2)
    return pic


def add_table(slide, rows, left, top, width, col_widths, font=11, header_fill=NAVY, row_h=Emu(300000)):
    tbl = slide.shapes.add_table(len(rows), len(rows[0]), Emu(left), Emu(top), Emu(width), row_h * len(rows)).table
    for j, w in enumerate(col_widths):
        tbl.columns[j].width = Emu(int(width * w))
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(font)
                    r.font.bold = i == 0 or (j == 0)
                    if i == 0:
                        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            cell.margin_top = cell.margin_bottom = Emu(30000)
            if i == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_fill
    return tbl


W = prs.slide_width
LEFT = 838200
TOP = 1690000
CONTENT_W = 10515600

# ---------------------------------------------------------------- slide 1: title
s1 = slides[0]
set_title(s1, "Real-Time Logistics Finished Goods DN Forecast: Deep Learning Prediction of 24-Hour Delivery Note Breaches")
for p in s1.shapes.title.text_frame.paragraphs:
    for r in p.runs:
        r.font.size = Pt(34)
sub = s1.placeholders[1]
set_bullets(
    sub,
    [
        (f"{NAME}", 0, True),
        (f"Matric No.: {MATRIC}", 0),
        (EMAIL, 0),
        ("MAXD 5213 Special Topics in Applied Data Science", 0),
    ],
    size=18,
)
for p in sub.text_frame.paragraphs:
    p.alignment = 2  # center

# ---------------------------------------------------------------- slide 2: pledge
s2 = slides[1]
for p in body(s2).text_frame.paragraphs:
    t = p.text.strip()
    fill = {"Full Name:": NAME, "Matric Number:": MATRIC, "Date:": DATE}.get(t)
    if fill:
        r = p.add_run()
        r.text = f" {fill}"
        r.font.bold = True
set_footer(s2)

# ---------------------------------------------------------------- slide 3: analytic plan (1/2)
s3 = slides[2]
set_title(s3, "2. Analytic Plan (1/2): Discovery & Initial Hypothesis")
set_bullets(
    body(s3),
    [
        "**Discovery – business problem framing**",
        ("Finished-goods Delivery Notes (DNs) must be loaded and their Close Loading List (CLL) closed within 24 h of import.", 1),
        ("Today the warehouse only knows a DN breached the target after it has happened – no early warning, no volume plan.", 1),
        ("Business question: at the moment a DN is imported, can we forecast if it will PASS (< 24 h) or FAIL (≥ 24 h), and how many DNs per day will be at risk?", 1),
        ("Stakeholders: logistics planners, warehouse supervisors (DCA & DCE), IT/ data team.", 1),
        "**Initial hypotheses**",
        ("H1: Breach risk rises when the live workload is high – many DNs imported in the last hours and a large open backlog.", 1),
        ("H2: Breach risk rises when throughput stalls – few loading lists closed recently / long time since last closure.", 1),
        ("H3: Location (DCA vs DCE), time-of-day, weekday and DN quantity shift the risk.", 1),
        ("H4: A deep neural network can learn these non-linear interactions better than a linear baseline.", 1),
    ],
    size=17,
)
set_footer(s3)

s3b = clone_slide(s3)
set_title(s3b, "2. Analytic Plan (2/2): Data & Model Planning")
shrink_body(s3b, 0.52)
set_bullets(
    body(s3b),
    [
        "**Data – FG Raw_Cleaned.csv**",
        (f"{s['total']:,} DNs, 1 Oct 2024 – 22 Oct 2025, 2 locations (DCA 180,727; DCE 101,496).", 1),
        ("Columns: DeliveryNo, ShipTo_IFX_Location, Quantity, ImportTime, Close Loading List_CLL, Total Process Time, Result.", 1),
        (f"Target Result: PASS 282,003 vs FAIL 220 (0.078%) – extremely imbalanced.", 1),
        ("Leakage control: CLL time and Total Process Time define the label, so they are NOT model inputs.", 1),
        "**Model planning – analytic technique**",
        ("Binary classification with a deep multilayer perceptron (PyTorch).", 1),
        ("18 engineered real-time features (workload, throughput, calendar, quantity, location).", 1),
        ("Stratified 70% train / 30% test split; class-weighted loss; threshold tuned on validation.", 1),
        ("Baselines: always-PASS and logistic regression.", 1),
    ],
    size=15,
)
add_picture(s3b, FIG / "volume_split.png", 6400000, 1900000, width=5500000)
move_after(s3b, s3)
set_footer(s3b)

# ---------------------------------------------------------------- slide 4: goals
s4 = slides[3]
set_bullets(
    body(s4),
    [
        "**G1 – Predict Result at import time:** build a deep learning model that classifies each new DN as PASS / FAIL using only information available when it is imported.",
        "**G2 – Logistics volume forecast:** aggregate the DN-level predictions into a daily / weekday forecast of PASS and at-risk FAIL volume per location (DCA, DCE).",
        "**G3 – Rigorous evaluation:** separate 70% training and 30% test data, and report accuracy, precision, recall, ROC-AUC and PR-AUC against baselines.",
        "**G4 – Deployment:** deliver an interactive Streamlit web app (dashboard + real-time what-if prediction) on Streamlit Community Cloud with source on GitHub.",
        "**G5 – Stakeholder communication:** visualise the results in a Tableau dashboard and document the model with a Model Card (Mitchell et al., 2019).",
    ],
    size=18,
)
set_footer(s4)

# ---------------------------------------------------------------- slide 5: main findings
s5 = slides[4]
set_bullets(
    body(s5),
    [
        f"**Key message: **24-hour breaches are rare (0.078%) and event-driven – they cluster on a few disrupted days – and are driven by live warehouse workload, not by the DN itself.",
        f"**Volume forecast is reliable: **the model reproduces daily/weekday PASS volume almost exactly (e.g. Mon forecast 13,711 vs actual 13,703 DNs) with {d['accuracy']:.2%} accuracy on the 30% test set ({s['test']:,} DNs).",
        f"**Better risk ranking than baseline: **DNN ROC-AUC {d['roc_auc']:.3f} vs logistic regression {lr['roc_auc']:.3f}; PR-AUC {d['pr_auc']:.3f} vs {lr['pr_auc']:.3f} (≈{d['pr_auc'] / lr['pr_auc']:.0f}× better, ≈{d['pr_auc'] / base_rate:.0f}× the base rate).",
        f"**Few false alarms, limited breach recall: **at the tuned threshold only {cm['fp']} false alarms out of {cm['tn'] + cm['fp']:,} PASS DNs, but {cm['tp']} of {s['test_fail']} FAIL DNs are caught (recall {d['recall_fail']:.1%}, precision {d['precision_fail']:.1%}).",
        "**Top drivers: **DNs imported in the last 6 h, loading lists closed in the last 6 h, and the open backlog – confirming H1 & H2.",
        "**Implication: **use the model as a workload-based early-warning / prioritisation score, not as a stand-alone guarantee of breach detection.",
    ],
    size=16,
)
set_footer(s5)

# ---------------------------------------------------------------- slide 6: approach
s6 = slides[5]
shrink_body(s6, 1.0, height=2300000)
set_bullets(
    body(s6),
    [
        "**Methodology: **Data Analytics Lifecycle – Discovery → Data preparation → Model planning → Model building → Communicate results → Operationalise.",
        "**Data preparation: **parse timestamps, sort by import time, per-location sliding windows (1 h / 6 h / 24 h) computed only from events BEFORE the DN import → no look-ahead leakage.",
        "**Modelling: **PyTorch DNN, StandardScaler, class-weighted BCE, AdamW, early stopping, F1-optimal threshold; scikit-learn for split, metrics & baseline.",
        "**Technology: **Python 3.12 · pandas · PyTorch 2 · scikit-learn · Streamlit 1.67 · Altair · Tableau Desktop 2025.3 · GitHub · Streamlit Community Cloud.",
    ],
    size=14,
)
rows = [
    ["Step", "Data Preparation", "Model Training", "Evaluation", "Deployment", "Visualisation"],
    ["Tool", "pandas / NumPy", "PyTorch DNN", "scikit-learn", "Streamlit Cloud", "Tableau"],
    ["Output", "18 features", "dnn_model.pt", "metrics.json", "Web app", "Dashboard"],
]
add_table(s6, rows, LEFT, 4250000, CONTENT_W, [1 / 6] * 6, font=13)
set_footer(s6)

# ---------------------------------------------------------------- slide 7: model description
s7 = slides[6]
shrink_body(s7, 0.55)
set_bullets(
    body(s7),
    [
        "**Model type: **feed-forward deep neural network (multilayer perceptron) for tabular binary classification.",
        "**Architecture: **18 inputs → Dense 128 → Dense 64 → Dense 32 → 1 sigmoid output. Each hidden layer: Batch Normalisation + ReLU + Dropout 0.2.",
        f"**Imbalance handling: **BCE loss with positive-class weight {m['pos_weight']:.1f} (√ of PASS:FAIL ratio) and decision threshold tuned to {m['threshold']:.2f}.",
        "**Training: **AdamW (lr 0.001, weight-decay 1e-4), batch 2,048, early stopping (patience 10) on validation PR-AUC; 15% of the training set used for validation.",
        "**Output: **P(FAIL) per DN → PASS / FAIL label; summing P(FAIL) gives expected breach volume per day.",
    ],
    size=15,
)
add_picture(s7, FIG / "training_importance.png", 6750000, 1900000, width=5200000)
set_footer(s7)

# ---------------------------------------------------------------- slides 8a-d: key points
s8 = slides[7]
set_title(s8, "7. Key Points (1/4): Tableau Dashboard")
b = place(body(s8), top=5650000, height=650000)
set_bullets(
    b,
    [
        f"Weekday forecast volume matches actual volume; confusion matrix on {s['test']:,} test DNs: {cm['tn']:,} TN · {cm['fp']} FP · {cm['fn']} FN · {cm['tp']} TP. Filters: location & import week.",
    ],
    size=13,
)
add_picture(s8, FIG / "dashboard_tableau_style.png", None, 1450000, height=4150000)
set_footer(s8)

s8b = clone_slide(s8)
set_title(s8b, "7. Key Points (2/4): ROC & PR Curves")
for sh in list(s8b.shapes):
    if sh.shape_type == 13:
        sh._element.getparent().remove(sh._element)
set_bullets(
    body(s8b),
    [
        f"ROC-AUC {d['roc_auc']:.3f}: the DNN ranks FAIL DNs well above PASS DNs. PR-AUC {d['pr_auc']:.3f} is ≈{d['pr_auc'] / base_rate:.0f}× the {base_rate:.2%} base rate – useful for prioritisation, but precision stays modest because breaches are so rare.",
    ],
    size=13,
)
add_picture(s8b, FIG / "roc_pr.png", None, 1450000, height=4150000)
move_after(s8b, s8)
set_footer(s8b)

s8c = clone_slide(s8b)
set_title(s8c, "7. Key Points (3/4): Histogram & FAIL Events")
for sh in list(s8c.shapes):
    if sh.shape_type == 13:
        sh._element.getparent().remove(sh._element)
set_bullets(
    body(s8c),
    [
        "Most DNs close well within 24 h (DCA median 4.5 h, DCE 7.9 h). The 220 FAIL DNs are concentrated on a few disruption days (26–27 Apr 2025, 30 Sep–1 Oct 2025, 31 Jan & 3 Feb 2025).",
    ],
    size=13,
)
add_picture(s8c, FIG / "eda.png", None, 1450000, height=4150000)
move_after(s8c, s8b)
set_footer(s8c)

s8d = clone_slide(s8c)
set_title(s8d, "7. Key Points (4/4): Model Comparison")
for sh in list(s8d.shapes):
    if sh.shape_type == 13:
        sh._element.getparent().remove(sh._element)
b = place(body(s8d), top=4550000, height=1500000)
set_bullets(
    b,
    [
        "Accuracy alone is misleading: an 'always PASS' rule already scores 99.92%.",
        "Logistic regression catches more FAILs only by raising ~18,000 false alarms (unusable in operations).",
        "The DNN gives the best ranking (ROC-AUC, PR-AUC) with very few false alarms → suitable as a prioritisation score.",
    ],
    size=14,
)


def r(blk):
    return [
        f"{blk['accuracy']:.2%}", f"{blk['precision_fail']:.1%}", f"{blk['recall_fail']:.1%}",
        f"{blk['roc_auc']:.3f}", f"{blk['pr_auc']:.3f}", f"{blk['confusion']['fp']:,}",
    ]


rows = [
    ["Model (30% test set)", "Accuracy", "Precision FAIL", "Recall FAIL", "ROC-AUC", "PR-AUC", "False alarms"],
    ["Deep neural network (tuned threshold)"] + r(d),
    ["Deep neural network (threshold 0.5)"] + r(m["dnn_threshold_0_5"]),
    ["Logistic regression (class-balanced)"] + r(lr),
    ["Baseline: always PASS"] + r(m["baseline_all_pass"]),
]
add_table(s8d, rows, LEFT, 1750000, CONTENT_W, [0.31, 0.11, 0.12, 0.11, 0.11, 0.11, 0.13], font=13, row_h=Emu(480000))
move_after(s8d, s8c)
set_footer(s8d)

# ---------------------------------------------------------------- slide 9: model card
s9 = slides[8]
for sh in list(s9.shapes):
    if sh.is_placeholder and sh.placeholder_format.idx == 1:
        sh._element.getparent().remove(sh._element)
set_title(s9, "8. Model Details: Simplified Model Card")
card = [
    ["Section (Mitchell et al., 2019)", "Description"],
    ["Model details", f"PyTorch DNN (MLP 128-64-32, BatchNorm, ReLU, Dropout 0.2), v1.0, {DATE}, by {NAME.title()}. Threshold {m['threshold']:.2f}."],
    ["Intended use", "Early-warning score for FG DN 24-h breach risk and daily volume planning at DCA/DCE. Decision support only – not for staff evaluation."],
    ["Factors", "Location (DCA/DCE), import hour/weekday/month, DN quantity, workload (imports, backlog), throughput (closures, hours since last close)."],
    ["Metrics", "Accuracy, precision/recall/F1 for FAIL & PASS, ROC-AUC, PR-AUC, false-alarm count (PR-AUC preferred due to imbalance)."],
    ["Evaluation data", f"Stratified 30% hold-out: {s['test']:,} DNs ({s['test_fail']} FAIL)."],
    ["Training data", f"Stratified 70%: {s['train']:,} DNs ({s['train_fail']} FAIL); 15% of it for validation/early stopping."],
    ["Quantitative analyses", f"Acc {d['accuracy']:.2%} · ROC-AUC {d['roc_auc']:.3f} · PR-AUC {d['pr_auc']:.3f} · FAIL precision {d['precision_fail']:.1%} / recall {d['recall_fail']:.1%} · {cm['fp']} false alarms. DCE recall lower than DCA."],
    ["Ethical considerations", "No personal data. Risk of over-trusting a PASS prediction; alerts must not be used to blame operators. Human-in-the-loop required."],
    ["Caveats & recommendations", "Only 220 FAIL events; random split may be optimistic for unseen disruption types. Retrain monthly; validate on a time-based split; monitor drift."],
]
add_table(s9, card, 317634, 1600000, 11556000, [0.22, 0.78], font=12, row_h=Emu(450000))
set_footer(s9)

# ---------------------------------------------------------------- slide 10: recommendations
s10 = slides[9]
set_bullets(
    body(s10),
    [
        "**Operational use: **deploy as an early-warning dashboard – rank open DNs by P(FAIL) every hour and escalate the top-risk DNs to supervisors; use expected FAIL volume for shift planning.",
        "**Production data pipeline: **stream ImportTime and CLL events from the WMS/ERP (e.g. SAP) into a scheduled job so workload features are computed live; the current app uses historical data.",
        "**Model governance: **retrain monthly, validate on a time-based (out-of-time) split, track PR-AUC and recall per location, and alert on data/concept drift.",
        "**Improve breach detection: **add causal signals (truck/dock availability, carrier delays, system downtime, public holidays) and try sequence models (LSTM/Temporal CNN) or gradient-boosted trees with SHAP explanations.",
        "**Threshold policy: **agree with stakeholders on the cost of a missed breach vs a false alarm and set the threshold per location accordingly.",
        "**Security & reliability: **keep credentials in st.secrets, restrict app access via SSO, version models (dnn_model.pt) and log every prediction for audit.",
    ],
    size=15,
)
set_footer(s10)

# ---------------------------------------------------------------- slide 11: references (2 slides)
s11 = slides[10]
set_title(s11, "10. References (1/2): Literature & Software")
set_bullets(
    body(s11),
    [
        "Dietrich, D., Heller, B., & Yang, B. (Eds.). (2015). Data science and big data analytics: Discovering, analyzing, visualizing and presenting data. Wiley.",
        "Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. Proceedings of the 32nd International Conference on Machine Learning, 37, 448\u2013456.",
        "Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. International Conference on Learning Representations.",
        "Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019). Model cards for model reporting. Proceedings of the Conference on Fairness, Accountability, and Transparency, 220\u2013229. https://doi.org/10.1145/3287560.3287596",
        "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., \u2026 Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. Advances in Neural Information Processing Systems, 32.",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., \u2026 Duchesnay, \u00c9. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825\u20132830.",
        "Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432",
        "Salesforce. (2025). Tableau Desktop (Version 2025.3) [Computer software]. https://www.tableau.com",
        "Snowflake Inc. (2026). Streamlit (Version 1.67) [Computer software]. https://streamlit.io",
    ],
    size=13,
)
place(body(s11), top=1450000, height=4850000)
set_footer(s11)

s11b = clone_slide(s11)
set_title(s11b, "10. References (2/2): Generative AI Use")
set_bullets(
    body(s11b),
    [
        "**References**",
        ("APA Style. (2025, September 9). Citing generative AI in APA Style: Part 1\u2014Reference formats. APA Style Blog. https://apastyle.apa.org/blog/cite-generative-ai-references", 1),
        ("GitHub. (2026). GitHub Copilot [AI coding assistant]. https://github.com/features/copilot", 1),
        (f"GitHub. (2026, December 16). Deep learning DN result forecast with Streamlit, Tableau and PowerPoint [Generative AI chat]. GitHub Copilot. {AI_ARCHIVE_URL}", 1),
        "**In-text citation example**",
        ("\u201cGitHub Copilot (GitHub, 2026), a generative AI tool, was used to scaffold the feature-engineering, PyTorch and Streamlit code.\u201d", 1),
        "**Declaration of generative AI use**",
        ("Used for: code scaffolding (feature engineering, DNN training, Streamlit pages), figure scripts and first drafts of slide text.", 1),
        ("Not used for: choosing the business problem, interpreting results or final conclusions \u2013 these are the author\u2019s own.", 1),
        ("All AI output was reviewed, executed and verified against the data; the full chat is preserved via A.I. Archives (https://aiarchives.org) at the URL above.", 1),
    ],
    size=15,
)
move_after(s11b, s11)
set_footer(s11b)

# ---------------------------------------------------------------- slide 12: URLs
s12 = slides[11]
set_bullets(
    body(s12),
    [
        "**1. Public GitHub repository (source code):**",
        (GITHUB_URL, 1),
        "**2. Deployed web application on Streamlit Community Cloud:**",
        (STREAMLIT_URL, 1),
        "**3. Recorded presentation & demonstration (max 30 min):**",
        (VIDEO_URL, 1),
        "**A.I. Archives (generative AI chat record):**",
        (AI_ARCHIVE_URL, 1),
    ],
    size=18,
)
set_footer(s12)

# ---------------------------------------------------------------- slide 13: thank you
s13 = slides[12]
set_bullets(s13.placeholders[1], [(NAME, 0, True), (EMAIL, 0)], size=20)
for p in s13.placeholders[1].text_frame.paragraphs:
    p.alignment = 2

prs.save(str(OUT))
print("Saved", OUT, "slides:", len(prs.slides))
