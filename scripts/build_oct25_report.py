"""Build the offline October25 research report from local artifacts (SLURM only)."""
import csv
import hashlib
import html
import json
import os
import shutil
from pathlib import Path
from string import Template
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/2026-10-25-one-image-adaptation-and-arithmetic"
ASSETS = OUT / "assets"
DATA = OUT / "data"
TEAL, BLUE, RUST, INK = "#23665d", "#426180", "#a04f3b", "#252724"
RUNS = [
    ("R01", "Page fine-tuning / mean style", "20261021-0813__hex_rank2_v3only_ood_mean_s0_10k"),
    ("R02", "Page fine-tuning / per-image style", "20261021-0813__hex_rank2_v3only_ood_fragment_s0_10k"),
    ("R03", "Same-style triplets / V3 loss on", "20261021-1009__hex_rank2_v3only_ood_triplet_struct1_bs170_s0_10k"),
    ("R04", "Same-style triplets / V3 loss off", "20261021-1009__hex_rank2_v3only_ood_triplet_struct0_bs170_s0_10k"),
    ("R05", "Random-style triplets / 256 images per cell", "20261021-1730__hex_rank2_v3only_ood_randomtriplet_struct0_bs170_s0_10k"),
    ("R06", "Random-style triplets / 16 images per cell", "20261023-1040__hex_rank2_v3only_ood_randomtriplet_struct0_16ppstyle_bs170_s0_10k"),
    ("R07", "Random-style triplets / 4 images per cell", "20261024-2023__hex_rank2_v3only_ood_randomtriplet_struct0_4ppstyle_bs170_s0_10k"),
    ("R08", "Random-style triplets / 1 image per cell / subset 0", "20261024-2136__hex_rank2_v3only_ood_randomtriplet_struct0_1ppstyle_bs170_s0_10k"),
    ("R09", "Random-style triplets / 1 image per cell / subset 1", "20261025-1000__hex_rank2_v3only_ood_randomtriplet_struct0_1ppstyle_sub1_bs170_s0_10k"),
    ("R10", "Frozen plus / 1 image per cell / subset 0", "20261025-1110__hex_rank2_finetune_codeRecon_1ppstyle_sub0_addw0049_s0_10k"),
    ("R11", "Frozen plus / 1 image per cell / subset 1", "20261025-1110__hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_s0_10k"),
    ("R12", "Image-EMA codebook / no arithmetic / subset 1", "20261031-1118__hex_rank2_v3only_1ppstyle_sub1_opencb_s0_10k"),
    ("R13", "Image-EMA codebook / frozen plus / subset 1", "20261031-1118__hex_rank2_finetune_codeRecon_1ppstyle_sub1_addw0049_opencb_s0_10k"),
]
SETTINGS = ["adaptation_mode", "finetune_input_mode", "decoder_style_mode",
            "finetune_structure_loss_weight", "finetune_train_pages_per_style", "finetune_subset_seed",
            "batch_size", "max_steps", "seed", "v3_adaptation_learning_rate", "v3_adaptation_weight_decay",
            "source_replay_enabled", "source_update_codebook", "ood_update_codebook", "resolved_loss_config",
            "plus_loss_weight", "target_grad_weight", "source_plus_checkpoint", "resolved_teacher",
            "source_mapping_dir", "mapping_max_pages", "val_max_pages", "v3_checkpoint",
            "resolved_v3_checkpoint_sha256"]


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def percent(value):
    return f"{100 * value:.3f}%"


def reference(key):
    return f'<a class="runref" href="#run-{key}">{key}</a>'


def table(headers, rows, classes=None, numeric=None, table_class=""):
    numeric = set(range(1,len(headers))) if numeric is None else set(numeric)
    def column_class(index):
        return " ".join(["num" if index in numeric else "", "primary-metric" if headers[index]=="Best OOD" else ""]).strip()
    head = "".join(f'<th scope="col" class="{column_class(i)}">{x}</th>' for i,x in enumerate(headers))
    body = []
    for index, row in enumerate(rows):
        cls = classes[index] if classes else ""
        cells = "".join(f'<td class="{column_class(i)}">{x}</td>' for i, x in enumerate(row))
        body.append(f'<tr class="{cls}">{cells}</tr>')
    return f'<div class="table-scroll"><table class="{table_class}"><thead><tr>' + head + '</tr></thead><tbody>' + "".join(body) + '</tbody></table></div>'


def metric_button(records, key, state, metric, css=""):
    value = records[key][state][metric]
    domain = "old" if metric=="seen" else "ood"
    label = f"{key}, {state}, {domain} recognition {percent(value)}; checkpoint visualizations"
    return (f'<button class="metric {css}" type="button" data-run="{key}" data-state="{state}" '
            f'data-domain="{domain}" aria-label="{html.escape(label)}">{percent(value)}</button>')


def results_table(records, keys, labels, baseline_key=None):
    baseline_key = baseline_key or keys[0]
    rows=[["Before fine-tuning",metric_button(records,baseline_key,"baseline","ood"),
           metric_button(records,baseline_key,"baseline","seen"),"0","&mdash;","&mdash;"]]
    for key,label in zip(keys,labels):
        rows.append([reference(key)+" "+label,metric_button(records,key,"best","ood"),
                     metric_button(records,key,"best","seen"),f'{records[key]["best_step"]:,}',
                     metric_button(records,key,"final","ood"),metric_button(records,key,"final","seen")])
    return table(["Experiment","Best OOD","Best old","Best step","Final OOD","Final old"],rows,
                 ["baseline-row"]+["" for _ in keys],table_class="result-table")


def loss_switch_table(arms):
    rows=[]
    for name,lam,alpha in arms:
        rows.append([name,"On / 1","On / 0.1",f"On / {lam:g}" if lam else "Off / 0",
                     f"On / {alpha:g}" if alpha else "Off / 0"])
    return ('<div class="loss-toolbar"><h3>Loss terms used</h3><button type="button" class="model-trigger" '
            'aria-haspopup="dialog">Model &amp; losses</button></div>'+table(
                ["Setting","L1 &middot; Recon","L2 &middot; Commit","L3 &middot; V3 loss",
                 "L4 &middot; Arithmetic"],rows,numeric=range(1,5),table_class="loss-switch")+
            '<p class="table-note">On / value = coefficient in the optimizer objective. '
            'L3 includes its four sub-losses once. L4 combines both arithmetic directions (&beta; = 1). '
            'Common pre-fine-tuning OOD recognition: 85.065%.</p>')


class Diagram:
    """Small scientific SVG diagrams, with explicit data and gradient routes."""
    def __init__(self, width, height, title):
        self.root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 {width} {height}", role="img")
        ET.SubElement(self.root, "title").text = title
        defs = ET.SubElement(self.root, "defs")
        for name, color in (("data", BLUE), ("grad", RUST)):
            marker = ET.SubElement(defs, "marker", id=name, viewBox="0 0 10 10", refX="8", refY="5", markerWidth="8", markerHeight="8", orient="auto-start-reverse")
            ET.SubElement(marker, "path", d="M 0 0 L 9 5 L 0 10 z", fill=color)
        ET.SubElement(self.root, "rect", width=str(width), height=str(height), fill="white")

    def text(self, x, y, content, size=16, color=INK, anchor="middle", weight="400"):
        node = ET.SubElement(self.root, "text", x=str(x), y=str(y), fill=color, **{
            "font-family": "Arial, Helvetica, sans-serif", "font-size": str(size),
            "text-anchor": anchor, "font-weight": weight})
        node.text = content
        return node

    def box(self, x, y, w, h, lines, frozen=False, data=False):
        fill = "#f3f4f1" if data else "#edf0f5" if frozen else "#eef5f0"
        stroke = "#b2b9b2" if data else BLUE if frozen else TEAL
        if data:
            ET.SubElement(self.root, "rect", x=str(x+6), y=str(y-6), width=str(w), height=str(h), fill="white", stroke=stroke)
        ET.SubElement(self.root, "rect", x=str(x), y=str(y), width=str(w), height=str(h), rx="5", fill=fill, stroke=stroke, **{"stroke-width": "1.5"})
        first = y + h/2 - (len(lines)-1)*12 + 5
        for i, line in enumerate(lines):
            self.text(x+w/2, first+i*24, line, 17 if i == 0 else 14, weight="600" if i == 0 else "400")

    def path(self, points, gradient=False):
        attributes = {"points": " ".join(f"{x},{y}" for x, y in points), "fill": "none",
                      "stroke": RUST if gradient else BLUE, "stroke-width": "2",
                      "marker-end": "url(#grad)" if gradient else "url(#data)"}
        if gradient:
            attributes["stroke-dasharray"] = "6 4"
        ET.SubElement(self.root, "polyline", **attributes)

    def loss(self, x, y, w, h, label, second):
        ET.SubElement(self.root, "ellipse", cx=str(x+w/2), cy=str(y+h/2), rx=str(w/2), ry=str(h/2), fill="#fbf1ed", stroke=RUST, **{"stroke-width": "1.5"})
        self.text(x+w/2, y+h/2-3, label, 17, RUST, weight="600")
        self.text(x+w/2, y+h/2+20, second, 14, RUST)

    def save(self, name):
        ET.ElementTree(self.root).write(ASSETS / name, encoding="utf-8", xml_declaration=True)


def model_diagrams():
    for adaptation in (False, True):
        d = Diagram(1200, 370, "V3 OOD page fine-tuning" if adaptation else "Original V3 source training")
        d.text(20, 27, "Green: trainable paths; blue: frozen weights; gray stacks: data", 14, TEAL, "start")
        d.text(1180, 27, "Blue arrows: forward data flow", 14, BLUE, "end")
        d.box(20, 125, 142, 100, ["OOD page" if adaptation else "Source page", "16 images", "one color"], data=True)
        d.box(225, 125, 170, 100, ["V3 encoder", "content + style", "BN updates"])
        d.box(475, 69, 205, 82, ["Fixed VQ + STE" if adaptation else "VQ + STE", "16 atoms x 512D", "no EMA updates" if adaptation else "EMA updates"], frozen=adaptation)
        d.box(475, 197, 205, 65, ["Style path + mean", "16 x 512D -> 512D"])
        ET.SubElement(d.root, "circle", cx="756", cy="168", r="22", fill="#f4f4f2", stroke="#a9afa8")
        d.text(756, 174, "+", 23)
        d.text(756, 211, "concat", 14)
        d.box(820, 125, 150, 100, ["Decoder", "BN updates"])
        d.box(1040, 125, 140, 100, ["Reconstructed", "page"], data=True)
        for points in ([(170,175),(215,175)],[(400,155),(435,155),(435,110),(465,110)],
                       [(400,195),(435,195),(435,230),(465,230)],
                       [(685,110),(715,110),(715,155),(727,155)],
                       [(685,230),(715,230),(715,181),(727,181)],
                       [(784,168),(810,168)],[(978,175),(1028,175)]):
            d.path(points)
        d.text(423, 98, "z_c", 16, BLUE)
        d.text(423, 252, "z_s", 16, BLUE)
        d.loss(20, 294, 225, 65, "L1: reconstruction", "weight 1")
        d.loss(270, 294, 255, 65, "L3: V3 loss", "four sub-losses; weight 1")
        d.loss(550, 294, 220, 65, "L2: commitment", "weight 0.1")
        if adaptation:
            d.text(995, 320, "No arithmetic / source replay", 16, RUST)
            d.text(995, 346, "No rank regularizer", 16, RUST)
        else:
            d.loss(810, 294, 370, 65, "Source-specific RANK2 regularizer", "weight 0.01; removed during fine-tuning")
        d.save("model_finetune.svg" if adaptation else "model_pretrain.svg")

    d = Diagram(1200, 500, "Matched frozen plus fine-tuning")
    d.text(20, 25, "Green: trainable   |   Blue: frozen   |   Gray: image data", 14, TEAL, "start")
    d.text(1180, 25, "Solid blue: data   /   Dashed rust: encoder gradients", 14, BLUE, "end")
    d.box(20, 166, 140, 100, ["x_a, x_b, x_c", "independent", "OOD colors"], data=True)
    d.box(220, 166, 165, 100, ["V3 encoder", "content + style", "BN updates"])
    d.box(445, 148, 165, 100, ["Fixed VQ", "e_a, e_b, e_c", "STE backward"], frozen=True)
    d.box(675, 76, 175, 90, ["Frozen plus F", "a/b codes in", "2048 x 3"], frozen=True)
    d.box(925, 76, 205, 90, ["Same fixed VQ", "predicted atom p", "STE backward"], frozen=True)
    d.box(675, 332, 175, 85, ["Decoder", "own image style", "BN updates"])
    d.box(925, 332, 205, 85, ["Reconstructed", "x_a, x_b, x_c"], data=True)
    d.loss(900, 216, 260, 77, "L4: arithmetic consistency", "pred MSE + beta target MSE")
    for points in ([(170,216),(210,216)],[(392,198),(435,198)],
                   [(615,176),(644,176),(644,121),(665,121)],[(858,121),(915,121)],
                   [(615,225),(650,225),(650,254),(890,254)],[(1030,174),(1030,206)],
                   [(610,238),(631,238),(631,356),(665,356)],
                   [(302,274),(302,393),(665,393)],[(860,374),(915,374)]):
        d.path(points)
    d.text(744, 243, "e_c (target)", 14, BLUE)
    d.text(483, 383, "own style z_s", 14, BLUE)
    d.path([(1155,251),(1180,251),(1180,48),(302,48),(302,156)], gradient=True)
    d.text(562, 65, "a/b and c encoder paths; frozen weights do not block input gradients", 13, RUST)
    d.text(20, 452, "Reconstruction: each image's content + style, not the addition prediction", 16, INK, "start")
    d.text(20, 479, "No replay or V3 loss. No L1 distance. Frozen plus; fixed codebook.", 16, RUST, "start")
    d.save("model_arithmetic.svg")


def full_finetune_diagram():
    d=Diagram(1400,760,"Full fine-tuning framework and numbered loss terms")
    d.text(24,28,"Green: trainable paths   |   Blue: frozen weights   |   Gray stacks: image data",15,TEAL,"start")
    d.text(1370,28,"Solid: data   /   Dashed rust: arithmetic gradients",15,BLUE,"end")
    d.box(25,155,150,100,["OOD images", "page or triplet", "x_i"],data=True)
    d.box(245,155,180,100,["V3 encoder", "z_i: content", "s_i: style / BN on"])
    d.box(495,155,175,100,["Fixed VQ + STE", "e_i = Q(z_i)", "same 16-atom bank"],frozen=True)
    d.box(745,75,190,90,["Frozen plus F", "e_a, e_b in", "2048 x 3 MLP"],frozen=True)
    d.box(1010,75,200,90,["Same fixed VQ", "p = Q(F(e_a,e_b))", "STE backward"],frozen=True)
    ET.SubElement(d.root,"ellipse",cx="1110",cy="315",rx="155",ry="88",
                  fill="#fbf1ed",stroke=RUST,**{"stroke-width":"1.5"})
    d.text(1110,282,"L4: arithmetic consistency",17,RUST,weight="600")
    d.text(1110,312,"MSE(p, stopgrad(e_c))",14,RUST)
    d.text(1110,337,"+ beta MSE(stopgrad(p), e_c)",14,RUST)
    d.text(1110,362,"beta = target-direction weight",12,RUST)
    d.loss(470,325,220,70,"L2: commitment","z_i versus stopgrad(e_i)")
    d.box(745,455,190,95,["Decoder", "concat(e_i, s_i*)", "BN on; trainable"])
    d.box(1010,455,200,95,["Reconstructed x_i", "not predicted sum"],data=True)
    d.loss(1000,610,225,70,"L1: reconstruction","reconstructed x_i vs x_i")
    d.loss(240,610,365,70,"L3: V3 loss (optional)","content + style + sample + fragment")
    routes=[[(184,205),(235,205)],[(433,205),(485,205)],
            [(678,185),(710,185),(710,120),(735,120)],[(945,120),(1000,120)],
            [(1110,175),(1110,217)],
            [(678,225),(900,225),(900,315),(945,315)],
            [(580,263),(580,315)],[(435,218),(450,218),(450,360),(460,360)],
            [(640,264),(710,264),(710,482),(735,482)],
            [(425,245),(440,245),(440,520),(735,520)],[(945,500),(1000,500)],
            [(1110,560),(1110,600)],[(335,265),(335,600)],
            [(660,265),(698,265),(698,580),(575,580),(575,600)],
            [(96,265),(96,710),(1110,710),(1110,690)]]
    for route in routes:
        d.path(route)
    d.text(790,213,"target atom e_c",15,BLUE)
    d.text(562,508,"s_i (or page mean)",15,BLUE)
    d.text(455,590,"Z, E, S statistics",15,BLUE)
    d.text(750,733,"Observed images x_i; no plus output is decoded",15,BLUE)
    d.path([(1273,315),(1300,315),(1300,49),(318,49),(318,145)],gradient=True)
    d.path([(1110,413),(1110,430),(1360,430),(1360,58),(358,58),(358,145)],gradient=True)
    d.text(675,44,"L4 gradients: prediction direction to a/b; target direction to c",13,RUST)
    d.text(25,90,"Frozen weights:",14,RUST,"start")
    d.text(25,112,"input gradients still pass",14,RUST,"start")
    d.save("model_full_finetuning.svg")


def loss_dictionary():
    """Formula sheet mirrors model/v3_loss.py and frozen_operator.py exactly."""
    rows=[
        ("L1","Reconstruction",r"$\mathrm{MSE}(\hat{X},X)$"),
        ("L2","Image commitment",r"$\mathrm{MSE}(Z,\mathrm{sg}(E))$"),
        ("L3a","Content",r"$[r-C_f/(C_b+\epsilon)]_+/r$"),
        ("L3b","Style",r"$[r-S_b/(S_f+\epsilon)]_+/r$"),
        ("L3c","Sample",r"$[r-S_b/(C_b+\epsilon)]_+/r$"),
        ("L3d","Fragment",r"$[r-C_f/(S_f+\epsilon)]_+/r$"),
        ("L3","V3 loss",r"$L_{3a}+L_{3b}+L_{3c}+L_{3d}$"),
        ("L4","Bidirectional arithmetic\nconsistency",
         r"$\mathrm{MSE}(p,\mathrm{sg}(e_c))$"+"\n"+r"$+\ \beta\,\mathrm{MSE}(\mathrm{sg}(p),e_c)$"),
        ("V3 entire","V3 entire loss",r"$L_1+0.1L_2+\lambda L_3$"),
        ("Total","Optimizer objective",r"$L_{\mathrm{V3\ entire}}+\alpha L_4$"),
    ]
    fig=plt.figure(figsize=(14,17),facecolor="white")
    ax=fig.add_axes([0,0,1,1]); ax.set_axis_off()
    ax.text(.03,.968,"Loss dictionary",fontsize=24,weight="bold",color=INK)
    ax.text(.03,.940,"IDs are shared by the framework and every experiment's loss table.",fontsize=14,color="#626963")
    xs=[.03,.17,.49]; top=.914; height=.039
    for x,label in zip(xs,["ID","Name","Formula (unweighted unless aggregate)"]):
        ax.text(x,top,label,fontsize=13,weight="bold",color=TEAL)
    y=top-.036
    for identifier,name,formula in rows:
        span=2 if identifier=="L4" else 1
        center=y-(span-1)*height/2
        ax.axhline(y+.022,xmin=.03,xmax=.97,color="#dde2dc",linewidth=.8)
        ax.text(xs[0],center,identifier,fontsize=14,va="center",weight="bold",color=RUST if identifier.startswith("L3") else INK)
        ax.text(xs[1],center,name,fontsize=14,va="center",linespacing=1.5)
        ax.text(xs[2],center,formula,fontsize=18,va="center",linespacing=1.5)
        y-=span*height
    lines=[
        ("Definitions",16,True),
        (r"$e_i=Q_{\mathrm{STE}}(z_i),\quad p=Q_{\mathrm{STE}}(F_{\mathrm{frozen}}(e_a,e_b)),\quad \hat{x}_i=D(e_i,s_i^*)$",18,False),
        ("Z / E / S: raw content / quantized content / unpooled style; shape [batch, fragments, 512].",14,False),
        ("s*: own image style for triplets; page-mean style for the mean-page baseline.",14,False),
        ("sg: stop-gradient; [u]+: max(u,0); MSE: mean over all tensor elements.",14,False),
        (r"$r=15,\quad \epsilon=10^{-5},\quad \lambda\in\{0,1\},\quad\alpha\in\{0,0.0049\},\quad\beta=1$",17,False),
        (r"$\mathrm{MPD}(U)=\frac{1}{n(n-1)}\sum_{i\ne j}\Vert U_i-U_j\Vert_2$",18,False),
        (r"$C_f=\frac{1}{2B}\sum_b[\mathrm{MPD}(Z_b)+\mathrm{MPD}(E_b)]$",18,False),
        (r"$C_b=\frac{1}{2}[\mathrm{MPD}(\overline{Z})+\mathrm{MPD}(\overline{E})]$",18,False),
        (r"$S_f=\frac{1}{B}\sum_b\mathrm{MPD}(S^{(b)}),\quad S_b=\mathrm{MPD}(\overline{S})$",18,False),
        ("Bars average fragments within each sample; f = within-sample, b = between-sample variability.",13,False),
        ("L3a-d are components of L3. L1 is a loss ID, not absolute distance. No rank/prediction-commit penalty.",13,False),
    ]
    positions=[.435,.402,.374,.349,.324,.296,.247,.198,.149,.100,.055,.028]
    for y,(line,size,bold) in zip(positions,lines):
        ax.text(.03,y,line,fontsize=size,weight="bold" if bold else "normal",va="center")
    finish_plot(fig,"loss_dictionary")


def configure_plots():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": "#626963", "ytick.color": "#626963",
        "axes.edgecolor": "#d5dbd5", "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "svg.fonttype": "none", "svg.hashsalt": "v5-20261025",
        "savefig.facecolor": "white", "figure.facecolor": "white"})


def finish_plot(fig, filename):
    fig.savefig(ASSETS / f"{filename}.svg", bbox_inches="tight", metadata={"Date": "2026-10-25"})
    fig.savefig(ASSETS / f"{filename}.png", dpi=170, bbox_inches="tight", metadata={"Software": "V5 report builder"})
    plt.close(fig)


def charts(records):
    configure_plots()
    fig, ax = plt.subplots(figsize=(10.5, 3.5), layout="constrained")
    keys = ["R03", "R04"]
    for offset, state, color, label in ((-.17,"best",BLUE,"Selected best"),(.17,"final",TEAL,"Final at 10k")):
        values = [100*records[k][state]["ood"] for k in keys]
        ax.barh(np.arange(2)+offset, values, .29, color=color, label=label)
        for y, value in zip(np.arange(2)+offset, values):
            ax.text(value+1, y, f"{value:.3f}%", va="center", fontsize=12)
    ax.set(yticks=[0,1], yticklabels=["V3 loss weight 1", "V3 loss weight 0"], xlim=(0,115), xticks=[0,25,50,75,100], xlabel="OOD test recognition (%)")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1.03), ncol=2, frameon=False)
    finish_plot(fig, "structure_comparison")

    keys = ["R05","R06","R07","R08","R09"]
    labels = ["256", "16", "4", "1\nsubset 0", "1\nsubset 1"]
    fig, axes = plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    for state, color, marker, label in (("best",BLUE,"o","Selected best"),("final",TEAL,"s","Final at 10k")):
        values = [100*records[k][state]["ood"] for k in keys]
        errors = [records[k][state]["ood_errors"] for k in keys]
        axes[0].plot(range(5), values, color=color, marker=marker, markersize=7, linewidth=2, linestyle="--" if state=="final" else "-", label=label)
        axes[1].plot(range(5), errors, color=color, marker=marker, markersize=7, linewidth=2, linestyle="--" if state=="final" else "-", label=label)
    axes[0].set(ylim=(94,100.3), yticks=[94,96,98,100], ylabel="OOD test recognition (%)", title="High accuracy, with a real one-image gap")
    axes[1].set(yscale="log", ylim=(.7,3000), ylabel="Errors / 32,768 images (log scale)", title="Near-ceiling differences still matter")
    for ax in axes:
        ax.set(xticks=range(5), xticklabels=labels, xlabel="Distinct images per color x symbol")
        ax.grid(axis="y", color="#e7eae6", linewidth=.7)
        ax.legend(frameon=False, loc="lower left" if ax is axes[0] else "upper left", fontsize=10)
    finish_plot(fig, "data_budget")

    fig, axes = plt.subplots(1,2,figsize=(12,4.2),layout="constrained")
    for ax, metric, title in zip(axes, ("ood","seen"), ("OOD recognition: incremental gain", "Old-style recognition: checkpoint tradeoff")):
        deltas = []
        for control, treatment in (("R08","R10"),("R09","R11")):
            for state in ("best","final"):
                deltas.append(100*(records[treatment][state][metric]-records[control][state][metric]))
        ax.barh(range(4), deltas, color=[TEAL if v>=0 else RUST for v in deltas], height=.55)
        for y, value in enumerate(deltas):
            ax.text(value + (.09 if value>=0 else -.09), y, f"{value:+.2f}", ha="left" if value>=0 else "right", va="center", fontsize=12)
        ax.axvline(0,color="#a4aaa4",linewidth=1)
        ax.set(yticks=range(4),yticklabels=["Subset 0 / best","Subset 0 / final","Subset 1 / best","Subset 1 / final"], title=title, xlabel="With arithmetic minus control (percentage points)")
        ax.set_xlim(min(0,min(deltas))-.65, max(deltas)+.85)
        ax.invert_yaxis()
    finish_plot(fig, "arithmetic_gain")


def crop_examples(provenance):
    manifest = read_json(ROOT / "runs" / RUNS[9][2] / "training_data_manifest.json")
    pages = {page["style"]: page for page in manifest["pages"]}
    examples = [
        ("triplet_same_cyan", "257", ["cyan"]*3),
        ("triplet_same_pink", "37a", ["pink"]*3),
        ("triplet_mixed_1", "257", ["cyan","gold","pink"]),
        ("triplet_mixed_2", "37a", ["magenta","gray","salmon"]),
    ]
    provenance["example_images"] = []
    for style in ("cyan","pink"):
        page=pages[style]
        fig,axes=plt.subplots(4,4,figsize=(6,6),layout="constrained")
        with Image.open(page["path"]) as im:
            for position,(symbol,ax) in enumerate(zip(page["symbols"],axes.flat)):
                ax.imshow(im.crop((position*32,0,(position+1)*32,im.height)).convert("RGB"),interpolation="nearest")
                ax.axis("off")
                ax.set_title(symbol,fontsize=13,pad=2)
        fig.savefig(ASSETS/f"page_{style}.png",dpi=160,bbox_inches="tight")
        plt.close(fig)
        provenance["example_images"].append({"figure":f"page_{style}","page_path":page["path"],"page_sha256":digest(Path(page["path"])),"display_layout":"4x4; original page order"})
    for name, symbols, styles in examples:
        fig, axes = plt.subplots(1,3,figsize=(7.4,3.2),layout="constrained")
        for ax, symbol, style in zip(axes, symbols, styles):
            page = pages[style]
            position = page["symbols"].index(symbol)
            with Image.open(page["path"]) as im:
                crop = im.crop((position*32,0,(position+1)*32,im.height)).convert("RGB")
            ax.imshow(crop,interpolation="nearest")
            ax.axis("off")
            ax.set_title(f"{symbol}  /  {style}",fontsize=15,pad=12)
            provenance["example_images"].append({"figure":name,"symbol":symbol,"style":style,"page_path":page["path"],"fragment_position":position,"page_sha256":digest(Path(page["path"]))})
        fig.savefig(ASSETS/f"{name}.png",dpi=180,bbox_inches="tight",facecolor="#f5f6f3")
        plt.close(fig)


def checkpoint_galleries(records,provenance):
    destination=ASSETS/"checkpoints"
    destination.mkdir(exist_ok=True)
    galleries={}
    for key,record in records.items():
        galleries[key]={}
        for state in ("baseline","best","final"):
            step=record[state]["step"]
            tag="baseline" if state=="baseline" else f"{state}_step_{step:08d}"
            payload={"title":f"{key} / {state} / step {step:,}","run":record["name"],"step":step,"plots":[],
                     "testOOD":percent(record[state]["ood"]),"testOld":percent(record[state]["seen"])}
            for domain,prefix in (("ood","ood"),("old","source")):
                base=ROOT/"runs"/record["name"]/"vis"
                meta=read_json(base/f"{prefix}_visuals_{tag}.json")
                assert meta["tag"]==tag
                count=sum(sum(row) for row in meta["current_code_match"]["confusion"])
                for kind,suffix,title in (("match","code_match", "code match"),("recon","reconstruction","reconstruction")):
                    source=base/f'{prefix}_{suffix}_{tag}{"_current" if kind=="match" else ""}.png'
                    sha=digest(source); dest=destination/f"{sha[:24]}.png"
                    if not dest.exists():
                        shutil.copy2(source,dest)
                    relative=str(dest.relative_to(OUT))
                    provenance["copied_figures"].append({"source":str(source.relative_to(ROOT)),"destination":relative,"sha256":sha})
                    description=(f'Validation code match: {percent(meta["current_code_match"]["matching_rate"])} over {count:,} fragments; current source mapping.'
                                 if kind=="match" else f'Reconstruction examples from {len(meta["page_paths"])} validation pages; each image uses its own encoded content and decoder style setting.')
                    payload["plots"].append({"id":domain+"-"+kind,"label":f'{"OOD" if domain=="ood" else "Old"} {title}',
                        "src":relative,"description":description})
            galleries[key][state]=payload
    save_json(DATA/"visualizations.json",galleries)
    # A local script works on file:// without the fetch restrictions on JSON files.
    (ASSETS/"visualizations.js").write_text("window.REPORT_VISUALS = "+json.dumps(galleries,ensure_ascii=True)+";\n")


def all_experiments_table(records):
    values={"ood":[records["R01"]["baseline"]["ood"]],"seen":[records["R01"]["baseline"]["seen"]]}
    for r in records.values():
        for metric in values:
            values[metric].append(r["best"][metric])
    def highlighted(key,state,metric):
        value=records[key][state][metric]
        css="metric-high" if value==max(values[metric]) else "metric-low" if value==min(values[metric]) else ""
        return metric_button(records,key,state,metric,css)
    rows=[["Before fine-tuning","Source / mean","0 OOD","&mdash;","&mdash;","&mdash;","Off",
           highlighted("R01","baseline","ood"),highlighted("R01","baseline","seen")]]
    for key,r in records.items():
        cfg=r["config"]
        mode={"page":"Page","same_style_triplet":"Same-style triplet","random_style_triplet":"Mixed-style triplet"}[cfg.get("finetune_input_mode","page")]
        style="mean" if cfg["decoder_style_mode"]=="page_mean" else "per image"
        pp=cfg.get("finetune_train_pages_per_style",0) or 256
        subset=str(cfg.get("finetune_subset_seed",0)) if pp<256 else "&mdash;"
        weight=cfg.get("finetune_structure_loss_weight",1)
        arithmetic=cfg.get("plus_loss_weight",0) if cfg["adaptation_mode"]=="v3_frozen_operator_ood" else 0
        link=f'<a class="runref" href="#run-{key}" title="{html.escape(r["label"])}">{key}</a>'
        vq="image EMA" if cfg["ood_update_codebook"] else "fixed VQ"
        rows.append([link,f"{mode} / {style} / {vq}",str(pp),subset,str(cfg["batch_size"]),f"{weight:g}",
                     f"{arithmetic:g} / 1" if arithmetic else "Off",highlighted(key,"best","ood"),highlighted(key,"best","seen")])
    return table(["Experiment","Input / style / VQ","Images / cell","Subset seed","Batch","V3 loss &lambda;",
                  "Arithmetic &alpha; / &beta;","Best OOD","Best old"],rows,["baseline-row"]+[""]*len(records),
                 numeric={2,3,4,5,6,7,8},table_class="all-experiments")


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Build reports inside a SLURM allocation, not on the login node")
    ASSETS.mkdir(parents=True, exist_ok=True)
    (DATA/"runs").mkdir(parents=True, exist_ok=True)
    records, provenance, exports = {}, {"date":"2026-10-25","updated":"2026-11-02","build_job_id":os.environ["SLURM_JOB_ID"],"runs":[]}, []
    page_lists = []
    for key, label, name in RUNS:
        directory = ROOT/"runs"/name
        config = yaml.safe_load((directory/"config.yaml").read_text())
        summary = read_json(directory/"adaptation_summary.json")
        metrics = [json.loads(line) for line in (directory/"metrics.jsonl").read_text().splitlines()]
        record = {"id":key,"name":name,"label":label,"config":{k:config[k] for k in SETTINGS if k in config},"best_step":summary["best_step"]}
        assert summary["final"]["step"]==10000 and config["seed"]==0
        selected=min((row for row in metrics if row["step"]>0),key=lambda row:row["val_objective"])
        assert selected["step"]==summary["best_step"], "Best is not loss-selected"
        assert config["source_update_codebook"] is False
        assert config["ood_update_codebook"] is (key in {"R12","R13"})
        if not config["ood_update_codebook"]:
            assert summary["codebook_max_abs_drift"]==0
        for state in ("baseline","best","final"):
            payload = summary[state]
            ood, seen = payload["ood_test"], payload["seen_test"]
            assert ood["all_total"] == 32768 and seen["all_total"] == 160000
            assert all(item["all_total"]==4096 for item in ood["per_style"].values())
            paths = [p["page_path"] if "page_path" in p else p["path"] for p in ood["page_records"]]
            page_lists.append(paths)
            val_objective=next(row["val_objective"] for row in metrics if row["step"]==payload.get("step",0))
            record[state] = {"step":payload.get("step",0),"ood":ood["all_accuracy"],"seen":seen["all_accuracy"],"val_objective":val_objective,"ood_errors":ood["all_total"]-ood["all_correct"],"active_codes":ood["active_codes"],"per_style":ood["per_style"],"ood_count":ood["all_total"],"seen_count":seen["all_total"]}
        assert record["baseline"]["ood"] == .85064697265625
        record["trajectory"] = [{k:r.get(k) for k in ("step","val_objective","val_operation_accuracy","source_val_operation_accuracy","val_label_majority_code_accuracy","codebook_max_abs_drift","plus_max_abs_drift")} for r in metrics]
        records[key] = record
        save_json(DATA/"runs"/f"{key}.json", record)
        exports.append({"id":key,"run":name,"best_step":record["best_step"],"baseline_ood":record["baseline"]["ood"],"best_ood":record["best"]["ood"],"final_ood":record["final"]["ood"],"best_seen":record["best"]["seen"],"final_seen":record["final"]["seen"],"final_active_codes":record["final"]["active_codes"]})
        provenance["runs"].append({"id":key,"run":name,"artifacts":{f:digest(directory/f) for f in ("config.yaml","adaptation_summary.json","metrics.jsonl")}})
    assert all(paths==page_lists[0] for paths in page_lists), "Test page lists differ"
    save_json(DATA/"results.json",records)
    with (DATA/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(exports[0]))
        writer.writeheader()
        writer.writerows(exports)

    audit_path=ROOT/"experiment_records/posthoc/20261025_finetune_arithmetic_acceptance/audit.json"
    audit=read_json(audit_path)
    shutil.copy2(audit_path,DATA/"arithmetic_acceptance.json")
    provenance["acceptance_audit_sha256"]=digest(audit_path)
    copies=[("R01","ood_reconstruction_baseline.png","page_reconstruction_before.png"),
            ("R01","ood_reconstruction_best_step_00006000.png","page_reconstruction_best.png"),
            ("R11","ood_reconstruction_final_step_00010000.png","arithmetic_reconstruction_final.png"),
            ("R11","adaptation_curves.png","arithmetic_curves.png")]
    provenance["copied_figures"]=[]
    for key,source,dest in copies:
        path=ROOT/"runs"/records[key]["name"]/"vis"/source
        shutil.copy2(path,ASSETS/dest)
        provenance["copied_figures"].append({"source":str(path.relative_to(ROOT)),"destination":f"assets/{dest}","sha256":digest(path)})
    model_diagrams()
    diagram=Diagram(640,300,"Opening the observed-image codebook path")
    diagram.box(15,60,175,80,["OOD images","same 128-image subset"],data=True)
    diagram.box(235,60,175,80,["Encoder","observed latents z"])
    diagram.box(455,60,170,80,["16 VQ atoms","image EMA"])
    diagram.path([(200,100),(225,100)])
    diagram.path([(420,100),(445,100)])
    diagram.text(320,195,"Only observed images update atoms.",19)
    diagram.text(320,230,"Decoder trains; prediction VQ stays frozen.",17)
    diagram.text(320,265,"Optional frozen plus: alpha = 0.0049, beta = 1.",17)
    diagram.save("open_codebook_flow.svg")
    full_finetune_diagram()
    charts(records)
    loss_dictionary()
    crop_examples(provenance)
    checkpoint_galleries(records,provenance)
    figures=ROOT/"research/figures"
    figures.mkdir(exist_ok=True)
    for source,name in (("model_full_finetuning.svg","2026-10-25-finetuning-model-with-losses.svg"),
                        ("loss_dictionary.svg","2026-10-25-finetuning-loss-dictionary.svg"),
                        ("loss_dictionary.png","2026-10-25-finetuning-loss-dictionary.png")):
        shutil.copy2(ASSETS/source,figures/name)
    save_json(DATA/"provenance.json",provenance)

    page_table=results_table(records,["R01","R02"],["Full page / mean style","Full page / per-image style"])
    structure_table=results_table(records,["R03","R04"],["Same-style triplet / V3 loss on","Same-style triplet / V3 loss off"])
    budget_table=results_table(records,["R05","R06","R07","R08","R09"],
        ["256 images/cell (32,768 total)","16 images/cell (2,048 total)","4 images/cell (512 total)",
         "1 image/cell / subset 0 (128 total)","1 image/cell / subset 1 (128 total)"])
    arithmetic_table=results_table(records,["R08","R10","R09","R11"],
        ["Subset 0 / no arithmetic","Subset 0 / + arithmetic","Subset 1 / no arithmetic","Subset 1 / + arithmetic"])
    open_table=results_table(records,["R09","R12","R11","R13"],
        ["Fixed VQ / no arithmetic","Image EMA / no arithmetic","Fixed VQ / frozen plus","Image EMA / frozen plus"])
    open_audit=ROOT/"experiment_records/posthoc/20261031_open_codebook_acceptance/comparison.csv"
    shutil.copy2(open_audit,DATA/"open_codebook_comparison.csv")
    provenance["open_codebook_audit_sha256"]=digest(open_audit)
    with open_audit.open() as stream:
        open_rows=list(csv.DictReader(stream))
    diagnostics=[]
    for arm,key,label in (("frozen_noadd","R09","Fixed VQ / no arithmetic"),
                          ("open_noadd","R12","Image EMA / no arithmetic"),
                          ("frozen_plus","R11","Fixed VQ / frozen plus"),
                          ("open_plus","R13","Image EMA / frozen plus")):
        row=next(r for r in open_rows if r["state"]=="final" and r["arm"]==arm)
        diagnostics.append([reference(key)+" "+label,percent(float(row["addition_number"])),
                                percent(float(row["lmca"])),percent(float(row["mlccr16"])),
                                f'{float(row["atom_mean_l2"]):.3f}'])
    open_diagnostics=table(["Final checkpoint","Addition number","LMCA","Healthy labels / 16","Atom L2 drift"],diagnostics)
    save_json(DATA/"provenance.json",provenance)
    initial_addition=read_json(ROOT/"runs"/records["R10"]["name"]/"adaptation_summary.json")["baseline"]["ood_addition"]
    addition_rows=[["Before fine-tuning (OOD 85.065%)",percent(initial_addition["addition_number_accuracy"]),
                    percent(initial_addition["addition_exact_code_accuracy"]),percent(initial_addition["label_majority_code_accuracy"])]]
    for result in audit["runs"]:
        a=result["states"]["final"]["posthoc_addition"]
        addition_rows.append([f'Subset {result["subset_seed"]} / {"+ arithmetic" if result["arm"]=="arithmetic" else "control"}',percent(a["addition_number_accuracy"]),percent(a["addition_exact_code_accuracy"]),percent(a["label_majority_code_accuracy"])])
    addition_table=table(["Final checkpoint","Addition number","Exact target code","LMCA"],addition_rows,["baseline-row","","emph","","emph"])
    details=[]
    for key,r in records.items():
        settings=r["config"]
        mode=settings.get("finetune_input_mode","page")
        structure=settings.get("finetune_structure_loss_weight",1)
        desc=f'Input: {mode}; decoder style: {settings["decoder_style_mode"]}; V3 loss weight: {structure}; batch: {settings["batch_size"]}; budget: 10,000 steps.'
        details.append(f'<details id="run-{key}"><summary>{key} / {html.escape(r["label"])}</summary><p class="run-name">{html.escape(r["name"])}</p><p>{html.escape(desc)}</p><p><a href="data/runs/{key}.json">Local config &amp; result extract</a> &middot; Best checkpoint: step {r["best_step"]:,}; OOD {percent(r["best"]["ood"])}; final OOD {percent(r["final"]["ood"])}.</p></details>')
    template=Template((ROOT/"scripts/report_templates/20261025.html").read_text())
    rendered=template.substitute(page_table=page_table,structure_table=structure_table,budget_table=budget_table,
        arithmetic_table=arithmetic_table,addition_table=addition_table,run_details="\n".join(details),
        open_table=open_table,open_diagnostics=open_diagnostics,
        open_losses=loss_switch_table([("05 / no arithmetic (fixed or open VQ)",0,0),("05 / frozen plus (fixed or open VQ)",0,.0049)]),
        page_losses=loss_switch_table([("01 / page fine-tuning",1,0)]),
        same_losses=loss_switch_table([("02 / R03: V3 loss on",1,0),("02 / R04: V3 loss off",0,0)]),
        budget_losses=loss_switch_table([("03 / all data budgets",0,0)]),
        arithmetic_losses=loss_switch_table([("04 / no-arithmetic controls",0,0),("04 / frozen plus",0,.0049)]),
        all_table=all_experiments_table(records))
    (OUT/"index.html").write_text(rendered)
    print(f"Built {OUT.relative_to(ROOT)}: {len(records)} runs; identical full test verified")


if __name__=="__main__":
    main()
