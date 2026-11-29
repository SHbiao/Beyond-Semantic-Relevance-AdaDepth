#!/usr/bin/env python3
"""Render a publication preview of the GA-HEL-R architecture without model calls."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--repo-root", type=Path, default=Path(".")); args = parser.parse_args()
    out = args.repo_root.resolve() / "figures" / "gahel_r" / "gahel_r_system"
    fig, ax = plt.subplots(figsize=(14, 4.4)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.4); ax.axis("off")
    nodes = [(0.3,2.0,1.35,0.7,"Frozen\nsocial-media post","#dae8fc"),(2.0,1.5,1.8,1.7,"Six frozen experts\nBM25 · BGE · Cross\nFull Cards · GA-HEL-S · GA-HEL-G","#d5e8d4"),(4.35,1.7,1.55,1.25,"Evidence features\nagreement · margins\nvalidation · conflicts","#fff2cc"),(6.45,1.7,1.75,1.25,"Pilot-frozen\ncorrectness estimators\nP(correct | evidence)","#f8cecc"),(8.75,2.8,1.55,0.75,"Full route\nhighest probability","#e1d5e7"),(8.75,0.75,1.55,0.9,"Selective route\nreview above\nrisk threshold","#e1d5e7"),(10.85,2.8,1.5,0.75,"Hierarchy validator\nlegal tuple","#d9eaf7"),(12.85,2.8,1.0,0.75,"Automatic\nevent link","#d5e8d4"),(10.85,0.75,1.5,0.9,"Human review\nnot correct by default","#fce4d6")]
    centers = {}
    for x,y,w,h,text,color in nodes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04",facecolor=color,edgecolor="#555555",linewidth=1.0)); ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=9); centers[text]=(x+w/2,y+h/2)
    def arrow(a,b,label="", label_dy=0.16):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="->",mutation_scale=13,linewidth=1.2,color="#555555"));
        if label: ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+label_dy,label,ha="center",fontsize=8)
    arrow((1.65,2.35),(2.0,2.35)); arrow((3.8,2.35),(4.35,2.35)); arrow((5.9,2.35),(6.45,2.35)); arrow((8.2,2.55),(8.75,3.18),"full coverage"); arrow((8.2,1.85),(8.75,1.2),"selective"); arrow((10.3,3.18),(10.85,3.18)); arrow((12.35,3.18),(12.85,3.18)); arrow((10.3,1.2),(10.85,1.2))
    fig.tight_layout(); fig.savefig(out.with_suffix(".png"),dpi=240); fig.savefig(out.with_suffix(".pdf")); plt.close(fig)
    print(out)


if __name__ == "__main__": main()
