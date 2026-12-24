"""Regenerate the six report figures from the published MVTec AD results."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
A = ROOT / "outputs/comparison/all15"
B = ROOT / "outputs/benchmarks/t4-002"
DATA = ROOT / "data/raw/mvtec-ad"
RUNS = json.loads((A / "protocol.json").read_bytes())["runs"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


mac = read(A / "macro.csv").set_index("model")
models = mac.index.tolist()
families = mac.map_family.unique().tolist()
image = read(A / "image_metrics.csv")
pixel = read(A / "pixel_metrics.csv")
cases = read(A / "per_image.csv")
timing = read(B / "overall.csv").set_index("model").loc[models]
au = image.pivot(index="category", columns="model", values="image_auroc")[models]
ap = pixel.pivot(index="category", columns="map_family", values="pixel_ap")[families]
labels = ["CAE ref.", "CAE adj.", "VAE raw", "VAE adj.", "PatchCore"]
ink, muted, light = "#152D45", "#466179", "#D8E2E7"
teal, rust, purple = "#00796F", "#B24529", "#704499"
colors = ["#587897", "#23578C", "#9874B1", purple, teal]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
    "axes.labelcolor": muted, "axes.edgecolor": light, "axes.linewidth": .7,
    "xtick.color": muted, "ytick.color": ink, "xtick.major.size": 0,
    "ytick.major.size": 0, "pdf.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False,
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / (name + ".png"), dpi=320, facecolor="white")
    fig.savefig(OUT / (name + ".pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


def heading(fig, x, y, text):
    fig.text(x, y, text, fontsize=12, weight="bold", va="top")


def category_grid():
    fig = plt.figure(figsize=(10, 5.52))
    cmap = LinearSegmentedColormap.from_list("sea", ["#F6F9FA", "#D0EAE5", "#76BCB1", "#167C77", "#123F54"])
    for j, (x, width, table, title, names) in enumerate([
        (.119, .457, au, "Image AUROC (%)", labels),
        (.598, .395, ap, "Pixel average precision (%)", labels[:2] + ["VAE", "PatchCore"])
    ]):
        heading(fig, x, .99, title)
        ax = fig.add_axes([x, .02, width, .85])
        arr = np.vstack([table.to_numpy(), table.mean().to_numpy()])
        ax.imshow(arr, aspect="auto", vmin=0, vmax=1, cmap=cmap)
        ax.set_xticks(range(len(names)), names, fontsize=9.4)
        ax.xaxis.tick_top()
        ax.set_yticks(range(16), [k.replace("_"," ").capitalize() for k in table.index] +
                      ["Macro"] if j == 0 else [""] * 16, fontsize=9.7)
        if j == 0:
            ax.get_yticklabels()[-1].set_weight("bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, row in enumerate(arr):
            for k, val in enumerate(row):
                best = val == row.max()
                ax.text(k, i, f"{val*100:.1f}", ha="center", va="center", fontsize=9.3,
                        color="white" if val >= .68 else ink, weight="bold" if best or i==15 else "normal")
                if best:
                    ax.add_patch(Rectangle((k-.46, i-.435), .92, .87, fill=False, lw=1.15,
                                           edgecolor="white" if val >= .68 else ink))
        for y in np.arange(.5, 15, 1):
            ax.axhline(y, color="white", lw=2.6 if y==14.5 else .5)
        for k in np.arange(.5, len(names), 1):
            ax.axvline(k, color="white", lw=.65)
    save(fig, "01_category_results")


def adjustment():
    fig = plt.figure(figsize=(10, 4.95))
    for k, (index, title) in enumerate([(0, "CAE"), (2, "VAE")]):
        x = .125 + k*.446
        heading(fig, x, .994, title + "   /   change in image AUROC (pp)")
        ax = fig.add_axes([x,.082,.406,.842])
        delta = 100*(au.iloc[:,index+1]-au.iloc[:,index])
        vals = list(delta) + [delta.mean()]
        ax.set(xlim=(-42,61), ylim=(15.6,-.6))
        ax.set_xticks([-30,-15,0,15,30,45], ["-30","-15","0","+15","+30","+45"])
        ax.set_yticks(range(16), [a.replace("_"," ").capitalize() for a in au.index]+["Macro"]
                      if not k else [""]*16, fontsize=9.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=light, lw=.6)
        ax.axvspan(-42,61,ymin=0,ymax=.066,color="#EDF2F4",zorder=-1)
        ax.axvline(0,color=muted,lw=.95)
        for i, v in enumerate(vals):
            c = teal if v>0 else rust
            ax.plot([0,v],[i,i],color=c,lw=2,solid_capstyle="round")
            ax.scatter(v,i,s=23 if i<15 else 41,color=c,marker="o" if i<15 else "D",zorder=4)
            side = 1 if v>=0 else -1
            ax.text(v+side*2.3,i,f"{v:+.1f}",color=c if i<15 else ink,weight="normal" if i<15 else "bold",
                    ha="left" if v>=0 else "right",va="center",fontsize=8.9)
    save(fig, "02_scoring_changes")


def decisions():
    fig = plt.figure(figsize=(10,4.05))
    for j,(cat, model) in enumerate([("grid",models[3]),("screw",models[1]),("leather",models[3])]):
        family = mac.loc[model,"map_family"]
        folder, cols = RUNS[family]
        preds = read(ROOT / "outputs" / folder / "predictions.csv")
        val = preds.loc[(preds.split=="validation") & preds.sample_id.str.startswith(cat+"/"), cols[model]]
        sub = cases[(cases.category==cat)&(cases.model==model)]
        cutoff = sub.threshold.iloc[0]
        groups = [val,sub[sub.defect=="good"].score,sub[sub.defect!="good"].score]
        x = .055 + j*.332
        heading(fig, x, .99, cat.capitalize()+"  /  "+model)
        fig.text(x,.885, f"AUROC {au.loc[cat,model]:.2%}     Cutoff {cutoff:.3f}", fontsize=9.6,color=muted)
        ax = fig.add_axes([x, .196, .275, .64])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=light, lw=.6)
        ax.axhline(cutoff, color=ink, linestyle=(0,(4,2)), lw=1.25)
        for i,(g,c) in enumerate(zip(groups,[muted,teal,rust])):
            jitter = np.random.default_rng(42+i).uniform(-.27,.27,len(g))
            ax.scatter(i+jitter,g,color=c,s=14,alpha=.77,edgecolor="white",linewidth=.26)
            ax.text(i,-.223,f"{(g>cutoff).sum()}/{len(g)}",transform=ax.get_xaxis_transform(),
                    ha="center",weight="bold",fontsize=10,color=c)
        ax.set_xlim(-.5,2.5)
        ax.set_xticks([0,1,2],["Val.\nnormal","Test\nnormal","Test\ndefect"], fontsize=9)
        ax.tick_params(axis="y",labelsize=9)
        ax.set_ylim(0,max(max(g) for g in groups)*1.08)
    save(fig,"03_fixed_cutoffs")


def size_bands():
    fig=plt.figure(figsize=(10,3.22))
    defects=cases[cases.defect!="good"]
    for i,(group,text) in enumerate([("<0.1%","Under 0.1%"),("0.1%-<1%","0.1% to under 1%"),(">=1%","1% or more")]):
        sub=defects[defects.size_band==group]
        n=sub.sample_id.nunique()
        x=.167+.281*i
        heading(fig,x,.993,text)
        fig.text(x,.845,f"{n} images  /  {sub.category.nunique()} categories",color=muted,fontsize=9.5)
        ax=fig.add_axes([x,.26,.231,.52])
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=light,lw=.65)
        ax.set(xlim=(0,1),ylim=(4.5,-.5))
        ax.set_yticks(range(5),models if not i else [""]*5,fontsize=10)
        ax.set_xticks([0,.5,1],["0%","50%","100%"], fontsize=9)
        for k,model in enumerate(models):
            part=sub[sub.model==model]
            recall=part.alert.mean()
            hit=part.peak_hit.eq(True).mean()
            ax.plot([hit,recall],[k,k],color="#95A8B6",lw=1.8)
            ax.scatter(recall,k,s=58,c=teal,edgecolor="white",linewidth=.5,zorder=3)
            ax.scatter(hit,k,s=41,marker="D",facecolor="white",edgecolor=rust,linewidth=1.6,zorder=4)
    ax.legend(handles=[plt.Line2D([],[],color=teal,marker="o",ms=8,lw=0,label="Alert on a defective image"),
                       plt.Line2D([],[],markeredgecolor=rust,markerfacecolor="white",marker="D",mew=1.4,ms=6,lw=0,
                                  label="Map maximum inside the mask")],
              loc="lower center",bbox_to_anchor=(.55,-.006),bbox_transform=fig.transFigure,
              ncol=2,frameon=False)
    save(fig,"04_defect_size")


def examples():
    selected = [("bottle","broken_small","Small break"), ("carpet","color","Color"),
                ("grid","broken","Broken"), ("leather","good","Normal")]
    paths = {}
    for key, (folder, _) in RUNS.items():
        root = ROOT / "outputs" / folder
        paths[key] = root, read(root / "predictions.csv").set_index("sample_id").map_path
    fig = plt.figure(figsize=(10, 8.2))
    step = .172
    for j,label in enumerate(["Image + mask","CAE reference","CAE adjusted","VAE shared","PatchCore"]):
        fig.text(.134+step*(j+.5),.992,label,ha="center",va="top",fontsize=10.6,weight="bold")
    for i,(cat,defect,label) in enumerate(selected):
        sample=f"{cat}/test/{defect}/000.png"
        decisions = cases[cases.sample_id==sample].set_index("model").alert
        y=.755-i*.233
        fig.text(.122,y+.121,cat.capitalize(),ha="right",weight="bold",size=11)
        fig.text(.122,y+.090,label,ha="right",color=muted,size=9.5)
        fig.text(.122,y+.054,"000",ha="right",color=muted,size=9)
        for j,family in enumerate([None]+families):
            x=.134+j*step+.006
            ax=fig.add_axes([x,y,.161,.161*10/8.2])
            ax.set_axis_off()
            if family is None:
                with Image.open(DATA / sample) as img:
                    ax.imshow(img.convert("RGB"))
                if defect!="good":
                    with Image.open(DATA/cat/"ground_truth"/defect/"000_mask.png") as f:
                        mask=np.asarray(f.convert("L"))>0
                    for color,w in [(ink,2.5),("#48FFE3",1.45)]:
                        ax.contour(mask.astype(float),levels=[.5],colors=color,linewidths=w)
                continue
            root, lookup=paths[family]
            z=np.load(root/lookup.loc[sample],allow_pickle=False)
            ax.imshow(z,cmap="inferno",vmin=z.min(),vmax=z.max(),interpolation="nearest")
            def decision(m):
                return ("Alert" if decisions.loc[m] else "Miss") if defect!="good" else (
                    "False alarm" if decisions.loc[m] else "Correct normal")
            caption=decision(family) if family!="VAE" else " / ".join(decision(m) for m in models[2:4])
            fig.text(x+.0805,y-.004,caption,ha="center",va="top",fontsize=8.55,
                     color=rust if "Miss" in caption or "False" in caption else teal,weight="bold")
    save(fig,"05_case_maps")


def runtime():
    fig = plt.figure(figsize=(10,3.17))
    heading(fig,.17,.995,"Latency per image (ms)")
    heading(fig,.678,.995,"Peak GPU allocation (MiB)")
    left=fig.add_axes([.166,.224,.454,.643])
    right=fig.add_axes([.678,.224,.296,.643])
    for j, ax in enumerate([left,right]):
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=light,lw=.7)
        ax.set_yticks(range(5),models if not j else [""]*5,fontsize=10)
        ax.set_ylim(4.55,-.55)
        ax.tick_params(axis="x",labelsize=9)
    left.set_xlim(0,14.4)
    left.set_xticks([0,3,6,9,12])
    right.set_xlim(0,346)
    right.set_xticks([0,100,200,300])
    for k,(_,r) in enumerate(timing.iterrows()):
        a,b=r.median_ms,r.p95_ms
        left.plot([a,b],[k,k],lw=2.5,color=colors[k],alpha=.6)
        left.scatter(a,k,color=colors[k],s=50,zorder=3)
        left.scatter(b,k,color="white",edgecolor=colors[k],linewidth=1.7,s=42,zorder=4)
        left.text(a-.25,k,f"{a:.2f}",ha="right",va="center",size=9.5)
        left.text(b+.25,k,f"{b:.2f}",ha="left",va="center",size=9.5)
        right.barh(k,r.max_gpu_mib,height=.46,color=colors[k])
        right.text(r.max_gpu_mib+6,k,f"{r.max_gpu_mib:.1f}",size=9.5,va="center")
    fig.text(.17,.026,"Filled point = median      Open point = 95th percentile",fontsize=9.4,color=muted)
    fig.text(.678,.026,"Largest of the 15 worker peaks",fontsize=9.4,color=muted)
    save(fig,"06_inference_cost")


if __name__ == "__main__":
    category_grid()
    adjustment()
    decisions()
    size_bands()
    examples()
    runtime()
