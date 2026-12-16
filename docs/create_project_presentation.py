"""Generate a concise French architecture/status presentation as a PowerPoint."""
from __future__ import annotations

import json
import math
import shutil
import struct
import zlib
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "presentation_projet_invisible_defect.pptx"
MEDIA = ROOT / "outputs" / "patchcore" / "bottle-001"
NAVY = "#101B35"
INK = "#18243A"
MUTED = "#65738A"
BG = "#F4F7FB"
TEAL = "#19B6A3"
BLUE = "#4C7DF0"
AMBER = "#F4B740"
RED = "#E46868"
WHITE = "#FFFFFF"
W, H = 13.333, 7.5
plt.rcParams["font.family"] = "DejaVu Sans"


def setup(title: str, kicker: str, n: int):
    fig = plt.figure(figsize=(W, H), dpi=120, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), W, H, boxstyle="square,pad=0", fc=BG, ec="none"))
    ax.text(.62, 6.92, kicker.upper(), color=TEAL, fontsize=9, fontweight="bold", va="center")
    ax.text(.62, 6.38, title, color=INK, fontsize=25, fontweight="bold", va="center")
    ax.plot([.62, 12.7], [6.02, 6.02], color="#DDE5EF", lw=1)
    ax.text(.62, .28, "THE INVISIBLE DEFECT   •   ARCHITECTURE & ÉTAT DU PROJET", color=MUTED, fontsize=7.5)
    ax.text(12.70, .28, f"{n:02d} / 10", color=MUTED, fontsize=8, ha="right")
    return fig, ax


def card(ax, x, y, w, h, title, body, color=BLUE, fs=11):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.025,rounding_size=0.14",fc=WHITE,ec="#E3EAF3",lw=1))
    ax.add_patch(FancyBboxPatch((x,y+h-.09),w,.09,boxstyle="round,pad=0,rounding_size=0.04",fc=color,ec=color))
    ax.text(x+.22,y+h-.35,title,color=INK,fontsize=13,fontweight="bold",va="top")
    ax.text(x+.22,y+h-.75,body,color=MUTED,fontsize=fs,va="top",linespacing=1.48)


def pill(ax,x,y,text,color=TEAL,w=1.35):
    ax.add_patch(FancyBboxPatch((x,y),w,.32,boxstyle="round,pad=.03,rounding_size=.12",fc=color,ec="none",alpha=.15))
    ax.text(x+w/2,y+.16,text,ha="center",va="center",fontsize=8,color=color,fontweight="bold")


def save(fig, n):
    path=ROOT/"docs"/".presentation_render"/f"slide_{n:02d}.png"
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=120,facecolor=BG); plt.close(fig)
    return path


def build_slides():
    imgs=[]
    fig,ax=setup("The Invisible Defect", "Présentation du projet", 1)
    ax.add_patch(FancyBboxPatch((7.5,1.0),5.1,4.55,boxstyle="round,pad=.03,rounding_size=.24",fc=NAVY,ec="none"))
    # stylized inspection image
    for i in range(8):
        ax.add_patch(Circle((8.0+i*.52,3.25+math.sin(i*.8)*.28),.18,fc=TEAL if i not in (4,5) else RED,ec="none",alpha=.9))
    ax.plot([7.95,12.0],[3.25,3.25],color="#46617D",lw=2)
    ax.add_patch(FancyBboxPatch((9.52,2.38),1.45,1.65,boxstyle="round,pad=.02,rounding_size=.1",fc="none",ec=RED,lw=2))
    ax.text(7.95,4.82,"INSPECTION VISUELLE",color="#B7C8E1",fontsize=9,fontweight="bold")
    ax.text(8.0,1.55,"NORMAL",color=TEAL,fontsize=9,fontweight="bold"); ax.text(10.0,1.55,"ANOMALIE",color=RED,fontsize=9,fontweight="bold")
    ax.text(.75,5.30,"Détecter et localiser",fontsize=29,fontweight="bold",color=INK)
    ax.text(.77,4.68,"les défauts industriels invisibles à l’œil nu",fontsize=17,color=MUTED)
    ax.text(.78,3.55,"Comparaison de trois approches de vision par ordinateur\nsur MVTec AD, avec une chaîne de données et une évaluation\ncommunes pour rendre les résultats comparables.",fontsize=13,color=INK,linespacing=1.6)
    pill(ax,.8,2.1,"CAE",BLUE,1); pill(ax,1.95,2.1,"VAE",TEAL,1); pill(ax,3.1,2.1,"PATCHCORE",AMBER,1.65)
    imgs.append(save(fig,1))

    fig,ax=setup("Le problème et l’objectif", "01 · pourquoi ce projet ?", 2)
    card(ax,.7,3.3,3.75,2.15,"Détecter","L’image contient-elle un défaut ?\nScore global → décision normale / anormale.",BLUE)
    card(ax,4.8,3.3,3.75,2.15,"Localiser","Où se trouve le défaut ?\nCarte d’anomalie → pixels suspects.",TEAL)
    card(ax,8.9,3.3,3.75,2.15,"Comparer","Quelle méthode fonctionne le mieux ?\nMême données, même protocole, mêmes métriques.",AMBER)
    ax.text(.85,2.55,"Cas d’usage étudié",fontsize=12,fontweight="bold",color=INK)
    ax.text(.85,2.08,"Inspection industrielle à partir d’images de produits normaux et défectueux.",fontsize=12,color=MUTED)
    ax.text(.85,1.48,"Résultat attendu : une décision par image + une heatmap interprétable, puis un bilan reproductible.",fontsize=11,color=INK)
    imgs.append(save(fig,2))

    fig,ax=setup("Vue d’ensemble de la structure", "02 · comment le dépôt est organisé", 3)
    # map folders in architecture
    nodes=[(.75,4.2,2.6,1.1,"data/ + splits/","Images · masques · découpage",BLUE),(3.75,4.2,2.6,1.1,"data_tools/","Audit · préparation",TEAL),(6.75,4.2,2.6,1.1,"models/","CAE · VAE · PatchCore",AMBER),(9.75,4.2,2.75,1.1,"outputs/","Scores · cartes · rapports",RED)]
    for x,y,w,h,t,b,c in nodes:
        card(ax,x,y,w,h,t,b,c,9)
    for x1,x2 in [(3.35,3.75),(6.35,6.75),(9.35,9.75)]:
        ax.add_patch(FancyArrowPatch((x1,4.75),(x2,4.75),arrowstyle="-|>",mutation_scale=12,color="#94A3B8",lw=1.6))
    card(ax,.95,1.35,3.55,1.65,"docs/ + notebooks/","Protocole, état d’avancement,\nanalyses exploratoires par catégorie.",BLUE,9)
    card(ax,4.9,1.35,3.55,1.65,"app.py","Dashboard Streamlit : métriques\net inspection des heatmaps.",TEAL,9)
    card(ax,8.85,1.35,3.55,1.65,"README + requirements","Installation, règles d’équipe\net dépendances partagées.",AMBER,9)
    imgs.append(save(fig,3))

    fig,ax=setup("Les 15 catégories sont dans le périmètre", "03 · MVTec AD & préparation", 4)
    stats=[("15","catégories"),("5 354","images"),("1 258","masques"),("2 903 / 726 / 1 725","train / validation / test")]
    for i,(v,l) in enumerate(stats):
        x=.75+i*3.12
        ax.add_patch(FancyBboxPatch((x,4.35),2.75,1.13,boxstyle="round,pad=.03,rounding_size=.15",fc=WHITE,ec="#E3EAF3"))
        ax.text(x+.2,5.03,v,color=INK,fontsize=16 if i==3 else 22,fontweight="bold"); ax.text(x+.2,4.62,l,color=MUTED,fontsize=9)
    groups=[(.8,1.35,7.35,2.48,"OBJETS · 10",["bottle","cable","capsule","hazelnut","metal_nut","pill","screw","toothbrush","transistor","zipper"],BLUE),
            (8.45,1.35,4.05,2.48,"TEXTURES · 5",["carpet","grid","leather","tile","wood"],TEAL)]
    for x,y,w,h,title,names,color in groups:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.025,rounding_size=.14",fc=WHITE,ec="#E3EAF3"))
        ax.text(x+.2,y+h-.34,title,color=color,fontsize=10,fontweight="bold")
        cols=5 if len(names)>5 else 2
        for j,name in enumerate(names):
            cx=x+.2+(j%cols)*(1.35 if cols==5 else 1.75)
            cy=y+h-.85-(j//cols)*.65
            ax.add_patch(FancyBboxPatch((cx,cy),1.25,.38,boxstyle="round,pad=.02,rounding_size=.09",fc=BG,ec="none"))
            ax.text(cx+.625,cy+.19,name,ha="center",va="center",fontsize=7.5,color=INK,fontweight="bold")
    ax.text(.9,.86,"Audit et splits prêts sur les 15 catégories · préparation RGB 224 × 224 · seed 42 · test officiel conservé.",fontsize=10,color=MUTED)
    imgs.append(save(fig,4))

    fig,ax=setup("Le parcours complet d’une image", "04 · pipeline", 5)
    steps=[("01","Image brute","MVTec AD"),("02","Préparer","RGB, 224²"),("03","Modèle","fit sur normal"),("04","Scorer","score + carte"),("05","Évaluer","seuil + métriques")]
    for i,(num,t,b) in enumerate(steps):
        x=.65+i*2.55
        ax.add_patch(Circle((x+.52,4.35),.42,fc=[BLUE,TEAL,AMBER,RED,NAVY][i],ec="none"))
        ax.text(x+.52,4.35,num,color=WHITE,fontsize=12,fontweight="bold",ha="center",va="center")
        ax.text(x+.52,3.55,t,color=INK,fontsize=12,fontweight="bold",ha="center")
        ax.text(x+.52,3.15,b,color=MUTED,fontsize=9,ha="center")
        if i<4: ax.add_patch(FancyArrowPatch((x+1.05,4.35),(x+2.0,4.35),arrowstyle="-|>",mutation_scale=13,color="#94A3B8",lw=1.5))
    card(ax,1.05,1.15,5.1,1.25,"Apprentissage / réglage","Apprendre sur train normal; choisir les paramètres avec validation normale.",TEAL,9)
    card(ax,7.1,1.15,5.1,1.25,"Test final","Geler modèle et règles avant d’évaluer sur les images officielles de test.",RED,9)
    imgs.append(save(fig,5))

    fig,ax=setup("Trois méthodes, trois intuitions", "05 · modèles comparés", 6)
    card(ax,.8,3.25,3.7,2.55,"CAE · reconstruction","Apprend à reconstruire des images normales.\nUne grande erreur locale suggère un défaut.\n\nStatut dépôt : guide d’équipe; code modèle à livrer.",BLUE,10)
    card(ax,4.82,3.25,3.7,2.55,"VAE · reconstruction probabiliste","Apprend une représentation latente des images normales.\nÉcart de reconstruction / anomalie localisée.\n\nStatut dépôt : guide d’équipe; code modèle à livrer.",TEAL,10)
    card(ax,8.84,3.25,3.7,2.55,"PatchCore · voisinage","Compare des descripteurs locaux à une mémoire de patches normaux.\nDistance élevée → patch suspect.\n\nImplémentation et run bottle présents.",AMBER,10)
    ax.text(.9,2.45,"Pour chaque méthode et catégorie : modèle ou mémoire dédiée, entraînement normal, validation normale, test officiel.",fontsize=11,color=INK)
    imgs.append(save(fig,6))

    fig,ax=setup("Les livrables d’un run", "06 · contrat de comparaison", 7)
    card(ax,.8,3.55,3.7,2.15,"predictions.csv","Une ligne par image de validation/test.\nID · split · score image · chemin de carte.",BLUE,10)
    card(ax,4.82,3.55,3.7,2.15,"Heatmaps .npy","Une carte float32 224 × 224 par image.\nValeurs brutes, finies, plus haut = plus anormal.",TEAL,10)
    card(ax,8.84,3.55,3.7,2.15,"run.json + poids","Versions, appareil, commit, split, seed,\nparamètres et checkpoint/mémoire exacte.",AMBER,10)
    ax.text(.9,2.65,"Bottle : 42 validation + 83 test = 125 lignes et 125 cartes attendues.",fontsize=12,fontweight="bold",color=INK)
    ax.text(.9,2.0,"Ce format rend les résultats joignables aux masques de vérité terrain et permet de refaire l’évaluation.",fontsize=10.5,color=MUTED)
    imgs.append(save(fig,7))

    fig,ax=setup("Le dashboard transforme les sorties en inspection", "07 · app.py / Streamlit", 8)
    image_path=ROOT/"data"/"raw"/"mvtec-ad"/"bottle"/"test"/"broken_small"/"000.png"
    map_path=MEDIA/"bottle"/"test"/"broken_small"/"000.npy"
    if image_path.exists() and map_path.exists():
        im=np.asarray(Image.open(image_path).convert("RGB")); hm=np.load(map_path)
        iax=fig.add_axes([.0675,.193,.2325,.44]); iax.imshow(im); iax.axis("off")
        hax=fig.add_axes([.33,.193,.2325,.44]); hax.imshow(hm,cmap="magma"); hax.axis("off")
        ax.text(2.45,1.18,"Image test",ha="center",color=MUTED,fontsize=9)
        ax.text(5.95,1.18,"Carte d’anomalie",ha="center",color=MUTED,fontsize=9)
    card(ax,8.05,3.45,4.15,1.85,"Ce que l’app sait faire","Découvrir les runs, calculer des métriques,\nvoir les erreurs et afficher image / heatmap / masque.",TEAL,10)
    card(ax,8.05,1.2,4.15,1.85,"Point à compléter","Le protocole demande Average Precision,\nlatence/mémoire, et comparaison agrégée multi-modèles.",RED,10)
    imgs.append(save(fig,8))

    fig,ax=setup("Couverture modèle : 15 catégories en vue", "08 · état réel des runs", 9)
    cats=["bottle","cable","capsule","carpet","grid","hazelnut","leather","metal_nut","pill","screw","tile","toothbrush","transistor","wood","zipper"]
    for i,name in enumerate(cats):
        col=i%3; row=i//3; x=.8+col*2.42; y=4.95-row*.79
        active=name=="bottle"
        fc="#E9F7F4" if active else WHITE; edge=TEAL if active else "#E3EAF3"
        ax.add_patch(FancyBboxPatch((x,y),2.16,.62,boxstyle="round,pad=.025,rounding_size=.1",fc=fc,ec=edge,lw=1))
        ax.text(x+.12,y+.39,name,fontsize=9,fontweight="bold",color=INK,va="center")
        ax.text(x+.12,y+.15,"PatchCore run" if active else "données + split prêts",fontsize=6.8,color=TEAL if active else MUTED,va="center")
    card(ax,8.35,3.25,4.0,2.3,"Run observé · bottle","PatchCore sur CPU\nAUROC image : 0,9913\nAUROC pixel : 0,9804\nAccuracy image : 96,39 %\n60 / 63 défauts détectés",AMBER,9)
    ax.text(.9,1.20,"CAE et VAE : aucun run livré dans le dépôt. Les 14 autres catégories ont leurs données et splits, mais pas encore de résultats modèle.",fontsize=9.5,color=INK)
    ax.text(.9,.82,"Les métriques bottle sont un exemple de run, pas une conclusion sur les 15 catégories.",fontsize=9,color=MUTED)
    imgs.append(save(fig,9))

    fig,ax=setup("Ce qui manque pour conclure", "09 · revue des oublis / prochaines étapes", 10)
    items=[("À FAIRE","Implémenter puis exécuter CAE et VAE sur bottle.",RED),("À FAIRE","Ajouter Average Precision image et pixel au calcul/reporting.",RED),("À FAIRE","Comparer les catégories communes; vérifier les exports automatiquement.",AMBER),("À FAIRE","Mesurer latence, mémoire, cas d’échec et taille des défauts.",AMBER),("À VÉRIFIER","Relire les 9 notebooks catégorie encore sans revue visuelle.",BLUE),("À VÉRIFIER","Confirmer l’invitation du 4e collaborateur (indiqué en attente dans le suivi).",BLUE)]
    for i,(tag,txt,c) in enumerate(items):
        y=5.25-i*.72
        pill(ax,.9,y,tag,c,1.15)
        ax.text(2.3,y+.16,txt,fontsize=11,color=INK,va="center")
    ax.add_patch(FancyBboxPatch((.9,.75),11.5,.65,boxstyle="round,pad=.03,rounding_size=.12",fc=NAVY,ec="none"))
    ax.text(1.2,1.075,"Priorité pratique : compléter un pipeline de bout en bout sur bottle pour les 3 méthodes, puis généraliser.",fontsize=11,color=WHITE,fontweight="bold",va="center")
    imgs.append(save(fig,10))
    return imgs


def xml_escape(s): return escape(str(s))


def package_pptx(images):
    # Each slide is a full-bleed high-resolution PNG. This keeps rendering consistent on any Office installation.
    from zipfile import ZipFile, ZIP_DEFLATED
    import io
    def put(z,name,data): z.writestr(name,data)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(OUT,"w",ZIP_DEFLATED) as z:
        put(z,"[Content_Types].xml",'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'''+''.join(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' for i in range(1,11))+'''</Types>''')
        put(z,"_rels/.rels",'''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/></Relationships>''')
        put(z,"ppt/presentation.xml",'''<?xml version="1.0" encoding="UTF-8"?><p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst>'''+''.join(f'<p:sldId id="{255+i}" r:id="rId{i+2}"/>' for i in range(10))+'''</p:sldIdLst><p:sldSz cx="12192000" cy="6858000" type="wide"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>''')
        rels='''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'''+''.join(f'<Relationship Id="rId{i+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i+1}.xml"/>' for i in range(10))+'''</Relationships>'''
        put(z,"ppt/_rels/presentation.xml.rels",rels)
        put(z,"ppt/slideMasters/slideMaster1.xml",'''<?xml version="1.0" encoding="UTF-8"?><p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMap accent1="4C7DF0" accent2="19B6A3" accent3="F4B740" accent4="E46868" accent5="101B35" accent6="65738A" bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" hlink="0000FF" folHlink="800080"/><p:sldLayoutIdLst><p:sldLayoutId id="1" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles/></p:sldMaster>''')
        put(z,"ppt/slideMasters/_rels/slideMaster1.xml.rels",'''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/></Relationships>''')
        put(z,"ppt/slideLayouts/slideLayout1.xml",'''<?xml version="1.0" encoding="UTF-8"?><p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1"><p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>''')
        put(z,"ppt/slideLayouts/_rels/slideLayout1.xml.rels",'''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>''')
        for i,path in enumerate(images,1):
            put(z,f"ppt/media/image{i}.png",path.read_bytes())
            put(z,f"ppt/slides/_rels/slide{i}.xml.rels",f'''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/image{i}.png"/></Relationships>''')
            sp=f'''<p:sp><p:nvSpPr><p:cNvPr id="2" name="Background"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="12192000" cy="6858000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="F4F7FB"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>'''
            pic=f'''<p:pic><p:nvPicPr><p:cNvPr id="3" name="Slide artwork {i}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rId2"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="12192000" cy="6858000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'''
            put(z,f"ppt/slides/slide{i}.xml",f'''<?xml version="1.0" encoding="UTF-8"?><p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>{sp}{pic}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>''')


if __name__ == "__main__":
    images=build_slides(); package_pptx(images)
    shutil.rmtree(ROOT/"docs"/".presentation_render", ignore_errors=True)
    print(f"Created {OUT} ({len(images)} slides, {OUT.stat().st_size:,} bytes)")
