"""Plot error diversity, class differences and directed versus uniform allocation."""
from pathlib import Path
import json
from decimal import Decimal, ROUND_HALF_UP
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from measures import HERE,PROJECT,OUT,MODELS

BLUE, RUST, MUTED, INK, GRID = "#115C73", "#8F482F", "#485457", "#20272C", "#D2D9D9"
F=HERE/"figures";F.mkdir(exist_ok=True)
MM=25.4
def style(ax):
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(pad=2,length=2.5,labelsize=7.6)
def export(fig,name):
    fig.savefig(F/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(F/(name+".png"),dpi=180)
    plt.close(fig)
def marker(marker,colour,filled=True):
    return Line2D([],[],ls="none",marker=marker,ms=5.4,mec=colour,mfc=colour if filled else "white",mew=.9)
def synth():
    df=pd.read_csv(OUT/"synthesis.csv")
    assert len(df)==40
    fig,axes=plt.subplots(2,3,figsize=(160/MM,88/MM))
    fig.subplots_adjust(left=.11,right=.985,bottom=.255,top=.925,wspace=.26,hspace=.22)
    cm=LinearSegmentedColormap.from_list("first",["#e7d3a8","#69989b","#06384a"])
    nm=Normalize(24,48)
    markers={"vertical":"o","horizontal":"s","square":"^"}
    # Shared x/y limits within each start make the height above the identity line literal.
    limits={"vertical":(-4.8,1.15),"square":(-4.3,2.1),"horizontal":(1.25,6.05)}
    ticks={"vertical":[-4,-2,0],"square":[-4,-2,0,2],"horizontal":[2,4,6]}
    for col,start in enumerate(("vertical","square","horizontal")):
        low,high=limits[start]
        for row,rule in enumerate(("replacement","averaging")):
            ax=axes[row,col];style(ax)
            ax.set(xlim=(low,high),ylim=(low,high),xticks=ticks[start],yticks=ticks[start])
            ax.plot([low,high],[low,high],color=MUTED,lw=.75,zorder=1)
            ax.axhline(0,color=GRID,lw=.48,zorder=0)
            if row==0:
                ax.set_title(start.capitalize()+" start",fontsize=9.2,weight="bold",pad=3)
                ax.tick_params(labelbottom=False)
            if col==0:
                ax.set_ylabel(("Replace" if row==0 else "Average")+"\nDirected (points)",fontsize=8.3)
            for v in df.query("start==@start and rule==@rule").itertuples():
                px,=ax.plot(v.random,v.directed,ls="none",marker=markers[v.action],ms=6.6,mfc=cm(nm(v.first_pct)),mec=INK,mew=.52)
                if v.model=="Adapted R34-Hist":
                    ax.plot(v.random,v.directed,marker="+",color="#ffffff",ms=4,mew=.75)
                np.testing.assert_allclose([px.get_xdata()[0],px.get_ydata()[0]],[v.random,v.directed])
    fig.text(.55,.165,"Random requests (expected contrast, points)",ha="center",fontsize=8.7)
    fig.legend([marker(m,INK,False) for m in markers.values()],["Vertical","Horizontal","Square"],title="Follow-up",title_fontsize=7.7,
        loc="lower left",bbox_to_anchor=(.066,.012),ncol=3,columnspacing=.8,handlelength=.85,handletextpad=.28,fontsize=7.7)
    cb=fig.colorbar(ScalarMappable(norm=nm,cmap=cm),cax=fig.add_axes([.56,.076,.35,.019]),orientation="horizontal",ticks=[24,32,40,48])
    cb.ax.tick_params(labelsize=7,pad=1,length=2)
    cb.ax.set_title("Starting-block accuracy (%)",fontsize=7.9,pad=1.6)
    export(fig,"Fig_allocation_synthesis")
def diversity():
    df=pd.read_csv(OUT/"joint_correctness.csv")
    fig,axes=plt.subplots(1,2,figsize=(160/MM,62/MM))
    fig.subplots_adjust(left=.11,right=.984,bottom=.285,top=.90,wspace=.22)
    markers=dict(zip(MODELS,["o","s","^"]))
    for ax,g,title in zip(axes,["directed","all"],["(a)  Confidence-directed requests","(b)  All photographs"]):
        style(ax);ax.set_axisbelow(True);ax.grid(axis="y",color=GRID,lw=.45)
        ax.axhline(0,color=MUTED,lw=.65)
        ax.set_title(title,loc="left",fontsize=9,weight="bold",pad=3)
        ax.set_xlabel("Yule’s Q for the two blocks",fontsize=8.4)
        ax.set_ylabel("Average − replace (points)",fontsize=8.4)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        for v in df.query("population==@g").itertuples():
            c=BLUE if v.action=="continue" else RUST
            line,=ax.plot(v.yule_q,v.average_minus_replace_on_scored_pp,marker=markers[v.model],ls="none",ms=5.4,
                        mec=c,mfc=c if v.action=="continue" else "white",mew=.95)
            np.testing.assert_allclose([line.get_xdata()[0],line.get_ydata()[0]],[v.yule_q,v.average_minus_replace_on_scored_pp])
    fig.legend([marker(m,INK,False) for m in markers.values()]+[marker("o",BLUE),marker("o",RUST,False)],
        [*MODELS,"Continuation","Separate recording"],loc="lower center",bbox_to_anchor=(.535,-.015),ncol=5,handlelength=.75,
        handletextpad=.25,columnspacing=.9,fontsize=7.8)
    export(fig,"Fig_error_diversity")
def heterogeneity():
    data=pd.read_csv(OUT/"class_distribution.csv")
    fig,axs=plt.subplots(2,3,figsize=(160/MM,79/MM),sharex=True,sharey=True)
    fig.subplots_adjust(left=.14,right=.99,bottom=.20,top=.91,wspace=.12,hspace=.13)
    edges=np.arange(2.5*np.floor(data.cohort_pp.min()/2.5)-1.25,2.5*np.ceil(data.cohort_pp.max()/2.5)+3,2.5)
    for row,(start,title) in enumerate([("vertical","Vertical to square"),("horizontal","Horizontal to vertical")]):
        for col,model in enumerate(MODELS):
            ax=axs[row,col];style(ax)
            ax.axvline(0,color=GRID,lw=.65,ls="--")
            if row==0: ax.set_title(model,fontsize=9.2,fontweight="bold",pad=3)
            if col==0: ax.set_ylabel(title+"\nClasses",fontsize=8.2)
            for rule,color,ls in (("replacement",BLUE,"-"),("averaging",RUST,"--")):
                vals=data.query("model==@model and start==@start and rule==@rule").cohort_pp
                bins,numbers=np.histogram(vals,bins=edges)
                assert len(vals)==bins.sum()==900
                ax.stairs(bins,numbers,fill=False,color=color,linestyle=ls,lw=1.05)
            ax.set_xticks([-30,-15,0,15,30]);ax.yaxis.set_major_locator(MaxNLocator(3,integer=True))
    fig.text(.55,.097,"Switch − continuation within a class (accuracy points)",fontsize=8.5,ha="center")
    fig.legend([Line2D([],[],color=BLUE),Line2D([],[],color=RUST,ls="--")],["Replacement","Averaging"],
        loc="lower center",bbox_to_anchor=(.55,-.024),ncol=2,fontsize=8.2)
    export(fig,"Fig_class_contrasts")
if __name__=="__main__":
    synth()
    diversity()
    heterogeneity()
