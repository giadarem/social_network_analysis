import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from pathlib import Path
import numpy as np

# --- Impostazione tema di base ---
sns.set_theme(style="whitegrid", context="notebook")

# --- Palette e Costanti ---
C = {
    "primary":   "#1f4e79",
    "secondary": "#c0653a",
    "accent":    "#3f8f6f",
    "violet":    "#7b5aa6",
    "gold":      "#b3872f",
    "teal":      "#2f7f93",
    "crimson":   "#9e3b4e",
    "grey":      "#6b7280",
    "text":      "#1f2933",
    "grid":      "#dfe3e8",
}
CAT = [C["primary"], C["secondary"], C["accent"], C["violet"],
       C["gold"], C["teal"], C["crimson"], C["grey"]]
SEQ = "viridis"
DIV = "RdBu_r"

# --- Aggiornamento rcParams ---
mpl.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.titlepad": 14,
    "axes.titlelocation": "left",
    "axes.labelsize": 11.5,
    "axes.labelcolor": C["text"],
    "axes.edgecolor": "#9aa5b1",
    "axes.linewidth": 0.9,
    "axes.axisbelow": True,
    "grid.color": C["grid"],
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
    "xtick.color": C["text"],
    "ytick.color": C["text"],
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "axes.prop_cycle": mpl.cycler(color=CAT),
})

# --- Funzioni di Utility e Plotting ---

def finalize(fig, filename=None, outdir=None):
    """
    Applica il tight_layout, salva la figura (solo se non esiste già) e la mostra.
    """
    fig.tight_layout()
    
    if filename is not None and outdir is not None:
        path_out = Path(outdir)
        path_out.mkdir(parents=True, exist_ok=True)
        file_path = path_out / filename
        
        if not file_path.exists():
            fig.savefig(file_path)
        else:
            print(f"ℹ️ Grafico '{filename}' già esistente, salvataggio saltato.")
            
    plt.show()


def annotate_bars(ax, fmt="{:.2f}", fontsize=10, color=C["text"], offset=6):
    """
    Aggiunge il valore numerico al di sopra o a destra di ogni barra in un barplot.
    Supporta sia grafici a barre verticali che orizzontali.
    """
    for p in ax.patches:
        width = p.get_width()
        height = p.get_height()
        
        # Ignora le barre con valore zero per mantenere il grafico pulito
        if width == 0 and height == 0:
            continue
            
        # Determina se il grafico è verticale o orizzontale in base a dove si sviluppa la barra
        if height > width:  # Barra verticale
            valore = height
            ax.annotate(
                fmt.format(valore),
                (p.get_x() + width / 2., valore),
                ha='center', va='bottom',
                xytext=(0, offset),
                textcoords='offset points',
                fontsize=fontsize, color=color
            )
        else:  # Barra orizzontale
            valore = width
            ax.annotate(
                fmt.format(valore),
                (valore, p.get_y() + height / 2.),
                ha='left', va='center',
                xytext=(offset, 0),
                textcoords='offset points',
                fontsize=fontsize, color=color
            )


def ranking_barh(data, label_col, value_col, title, xlabel, top=15,
                 color=None, cmap=None, fmt="{:.3f}", figsize=(10, 7),
                 subtitle=None):
    """Classifica orizzontale ordinata, con il valore scritto accanto a ogni barra."""
    d = data.nlargest(top, value_col).sort_values(value_col)
    fig, ax = plt.subplots(figsize=figsize)
    
    if cmap is not None:
        vals = d[value_col].to_numpy(dtype=float)
        lo, hi = float(vals.min()), float(vals.max())
        norm = plt.Normalize(lo, hi if hi > lo else lo + 1e-9)
        colors = plt.get_cmap(cmap)(0.25 + 0.65 * norm(vals))
    else:
        colors = color or C["primary"]
        
    bars = ax.barh(d[label_col].astype(str), d[value_col], color=colors, edgecolor="none")
    span = float(d[value_col].max()) or 1.0
    ax.set_xlim(0, span * 1.18)
    
    for bar, v in zip(bars, d[value_col]):
        ax.text(v + span * 0.015, bar.get_y() + bar.get_height() / 2,
                fmt.format(v), va="center", ha="left", fontsize=10, color=C["text"])
                
    ax.set_title(title)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=10,
                color=C["grey"], va="bottom")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    sns.despine(ax=ax, left=True)
    
    return fig, ax


def label_line_ends(ax, x, y, text, color, dx=0.12, fontsize=9.5):
    """Etichetta una spezzata alla sua estremita' destra, al posto della legenda.

    Con piu' di quattro o cinque serie una legenda costringe il lettore a un
    continuo avanti-indietro fra curva e riquadro: scrivere il nome accanto
    alla fine della curva elimina questo passaggio.
    """
    ax.text(x + dx, y, text, color=color, fontsize=fontsize,
            va="center", ha="left", fontweight="semibold")


def annotated_heatmap(data, ax, cmap=None, fmt=".2f", cbar=True):
    """
    Genera una heatmap con annotazioni leggibili e assi puliti.
    """
    if cmap is None:
        cmap = plt.get_cmap(DIV)
        
    sns.heatmap(
        data, 
        ax=ax, 
        cmap=cmap, 
        annot=True, 
        fmt=fmt,
        cbar=cbar,
        cbar_kws={"shrink": .8},
        linewidths=.5,
        linecolor='white'
    )
    
    # Corregge la rotazione delle etichette degli assi
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha='center')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, va='center')