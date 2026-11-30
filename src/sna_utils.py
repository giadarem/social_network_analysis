from pathlib import Path
from itertools import combinations
import re
import numpy as np
import pandas as pd
import networkx as nx

# Mappatura dei volumi della saga ai rispettivi file di dataset relazionali.
BOOK_FILES = {
    1: "asoiaf-book1-edges.csv",
    2: "asoiaf-book2-edges.csv",
    3: "asoiaf-book3-edges.csv",
    4: "asoiaf-book4-edges.csv",
    5: "asoiaf-book5-edges.csv",
}

# Insieme canonico di riferimento per le casate nobiliari maggiori di Westeros.
MAJOR_HOUSES = {
    "Stark", "Lannister", "Baratheon", "Targaryen", "Greyjoy",
    "Tyrell", "Martell", "Tully", "Arryn", "Bolton", "Frey",
    "Mormont", "Clegane", "Tarly", "Karstark", "Umber", "Glover",
    "Manderly", "Reed", "Dayne", "Florent", "Royce", "Mallister",
    "Blackwood", "Bracken", "Baelish", "Seaworth", "Payne",
    "Selmy", "Connington", "Tarth"
}

# Dizionario di override deterministico per la risoluzione di varianti nominali, bastardi, titoli e toponimi.
HOUSE_OVERRIDES = {
    "Jon Snow": "Stark",
    "Jon-Snow": "Stark",
    "Ramsay Snow": "Bolton",
    "Ramsay-Snow": "Bolton",
    "Ramsay Bolton": "Bolton",
    "Ramsay-Bolton": "Bolton",
    "Brienne of Tarth": "Tarth",
    "Brienne-of-Tarth": "Tarth",
    "The Hound": "Clegane",
    "The-Hound": "Clegane",
    "Sandor Clegane": "Clegane",
    "Kingslayer": "Lannister",
    "Littlefinger": "Baelish",
    "Petyr Baelish": "Baelish",
    "Maester Aemon": "Targaryen",
    "Aemon Targaryen": "Targaryen",
    "Aemon-Targaryen-(Maester-Aemon)": "Targaryen",
}

def load_books(dataset_dir="../dataset"):
    """
    Carica i dataframe dei singoli volumi della saga a partire dalla directory del dataset.
    """
    dataset_dir = Path(dataset_dir)
    frames = {}
    for book, filename in BOOK_FILES.items():
        path = dataset_dir / filename
        if path.exists():
            df = pd.read_csv(path)
            df["book"] = book
            frames[book] = df
    return frames

def clean_edges(df):
    """
    Esegue la pulizia e la normalizzazione strutturale delle liste di archi,
    gestendo la direzionalità, filtrando i pesi nulli o negativi e consolidando i duplicati.
    """
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    rename = {"source": "source", "target": "target", "weight": "weight", "type": "type"}
    out = out.rename(columns=rename)
    
    required = {"source", "target", "weight"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    out["source"] = out["source"].astype(str).str.strip()
    out["target"] = out["target"].astype(str).str.strip()
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    out = out.dropna(subset=["source", "target", "weight"])
    out = out[(out["source"] != "") & (out["target"] != "")]
    out = out[out["weight"] > 0]
    out = out[out["source"] != out["target"]].copy()

    # Normalizzazione vettoriale delle coppie di nodi per grafi non orientati.
    swap_mask = out["source"] > out["target"]
    out.loc[swap_mask, ["source", "target"]] = out.loc[swap_mask, ["target", "source"]].values

    agg = {"weight": "sum"}
    if "type" in out.columns:
        agg["type"] = "first"
    if "book" in out.columns:
        agg["book"] = "first"
        
    out = out.groupby(["source", "target"], as_index=False).agg(agg)
    return out

def build_graph(df):
    """
    Costruisce un grafo pesato non orientato a partire da un dataframe di archi normalizzati.
    """
    G = nx.Graph()
    for _, r in df.iterrows():
        G.add_edge(r["source"], r["target"], weight=float(r["weight"]))
    return G

def graph_summary(G):
    """
    Calcola un profilo topologico descrittivo sintetico per il grafo in input.
    """
    n, m = G.number_of_nodes(), G.number_of_edges()
    return {
        "nodes": n,
        "edges": m,
        "density": nx.density(G) if n > 1 else 0.0,
        "components": nx.number_connected_components(G) if n else 0,
        "giant_component_size": len(max(nx.connected_components(G), key=len)) if n else 0,
        "total_weight": sum(d.get("weight", 1) for _, _, d in G.edges(data=True)),
        "avg_degree": (2 * m / n) if n else 0,
    }

def centrality_dataframe(G):
    """
    Estrae e tabula un set multidimensionale di metriche di centralità per ciascun nodo del grafo.
    """
    if G.number_of_nodes() == 0:
        return pd.DataFrame()
    degree = nx.degree_centrality(G)
    weighted = dict(G.degree(weight="weight"))
    close = nx.closeness_centrality(G, distance=None)
    between = nx.betweenness_centrality(G, weight=None, normalized=True)
    try:
        eigen = nx.eigenvector_centrality(G, max_iter=3000, weight="weight")
    except nx.PowerIterationFailedConvergence:
        eigen = nx.eigenvector_centrality(G, max_iter=5000)
    pagerank = nx.pagerank(G, weight="weight")
    rows = []
    for n in G.nodes():
        rows.append({
            "character": n,
            "degree_centrality": degree[n],
            "degree_count": G.degree(n),
            "weighted_degree": weighted[n],
            "closeness": close[n],
            "betweenness": between[n],
            "eigenvector": eigen[n],
            "pagerank": pagerank[n],
        })
    return pd.DataFrame(rows).sort_values("weighted_degree", ascending=False)

def louvain_partition(G, seed=42):
    """
    Esegue il partizionamento a comunità mediante l'algoritmo di Louvain ottimizzato per grafi pesati.
    """
    if G.number_of_nodes() == 0:
        return {}
    if hasattr(nx.community, "louvain_communities"):
        communities = nx.community.louvain_communities(G, weight="weight", seed=seed)
    else:
        try:
            import community as community_louvain
            p = community_louvain.best_partition(G, weight="weight", random_state=seed)
            return p
        except Exception:
            communities = list(nx.community.greedy_modularity_communities(G, weight="weight"))
    return {node: i for i, c in enumerate(communities) for node in c}

def partition_metrics(G, partition):
    """
    Valuta la qualità strutturale di una partizione a comunità calcolando la modularità e indicatori descrittivi.
    """
    if not partition:
        return {"communities": 0, "modularity": np.nan, "largest_community": 0}
    comms = {}
    for n, c in partition.items():
        comms.setdefault(c, set()).add(n)
    communities = list(comms.values())
    mod = nx.community.modularity(G, communities, weight="weight")
    return {
        "communities": len(communities),
        "modularity": mod,
        "largest_community": max(map(len, communities)),
    }

def infer_house(node_name):
    """
    Inferisce l'appartenenza dinastica di un personaggio mediante override deterministici
    e tecniche di pattern matching e reverse token-matching sulle stringhe.
    """
    raw_name = str(node_name).strip()
    if raw_name in HOUSE_OVERRIDES:
        return HOUSE_OVERRIDES[raw_name]
    
    clean_name = re.sub(r"\(.*?\)", "", raw_name)
    clean_name = clean_name.replace("-", " ").replace("_", " ").strip()
    
    if clean_name in HOUSE_OVERRIDES:
        return HOUSE_OVERRIDES[clean_name]
        
    tokens = clean_name.split()
    if not tokens:
        return "Unknown"
        
    for token in reversed(tokens):
        cap = token.capitalize()
        if cap in MAJOR_HOUSES:
            return cap
            
    return "Unknown"

def house_mapping(nodes):
    """
    Mappa una collezione di nodi testuali alle rispettive casate di appartenenza inferite.
    """
    return {n: infer_house(n) for n in nodes}

def house_network(G, mapping):
    """
    Genera il grafo contratto delle casate (H), aggregando i flussi relazionali inter-fazione
    ed escludendo i nodi non affiliati e le interazioni interne ai medesimi gruppi.
    """
    H = nx.Graph()
    for u, v, d in G.edges(data=True):
        hu = mapping.get(u, "Unknown")
        hv = mapping.get(v, "Unknown")
        
        # Filtra i nodi privi di affiliazione nota e le relazioni intra-casata.
        if hu == "Unknown" or hv == "Unknown" or hu == hv:
            continue
            
        w = float(d.get("weight", 1.0))
        if H.has_edge(hu, hv):
            H[hu][hv]["weight"] += w
        else:
            H.add_edge(hu, hv, weight=w)
    return H

def temporal_character_table(book_graphs):
    """
    Costruisce una tabella dinamica longitudinale per il monitoraggio della forza relazionale dei personaggi volume per volume.
    """
    rows = []
    all_nodes = sorted(set().union(*(set(G.nodes()) for G in book_graphs.values())))
    for n in all_nodes:
        row = {"character": n}
        for b, G in book_graphs.items():
            row[f"book_{b}_weighted_degree"] = G.degree(n, weight="weight") if n in G else 0
        rows.append(row)
    return pd.DataFrame(rows)

def jaccard_similarity(a, b):
    """
    Calcola il coefficiente di similarità di Jaccard tra due insiemi di elementi discreti.
    """
    a, b = set(a), set(b)
    union = a | b
    return len(a & b) / len(union) if union else 1.0

def robustness_curve(G, strategy="degree", fractions=None, seed=42):
    """
    Simula processi di percolazione e degradazione strutturale della rete
    a seguito dell'asportazione iterativa di nodi secondo differenti strategie di attacco.
    """
    if fractions is None:
        fractions = np.linspace(0, 0.8, 17)
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    rows = []
    for frac in fractions:
        k = int(round(frac * len(nodes)))
        H = G.copy()
        if strategy == "random":
            removed = rng.choice(nodes, size=k, replace=False).tolist() if k else []
        else:
            if strategy == "degree":
                score = dict(G.degree())
            elif strategy == "betweenness":
                score = nx.betweenness_centrality(G)
            elif strategy == "pagerank":
                score = nx.pagerank(G, weight="weight")
            else:
                raise ValueError(strategy)
            removed = [n for n, _ in sorted(score.items(), key=lambda x: x[1], reverse=True)[:k]]
        H.remove_nodes_from(removed)
        giant = len(max(nx.connected_components(H), key=len)) if H.number_of_nodes() else 0
        rows.append({
            "fraction_removed": frac,
            "remaining_nodes": H.number_of_nodes(),
            "giant_component_fraction": giant / len(nodes) if nodes else 0,
            "components": nx.number_connected_components(H) if H.number_of_nodes() else 0
        })
    return pd.DataFrame(rows)