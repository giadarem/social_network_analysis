# Social Network Analysis — Enhanced Project

Progetto universitario di Data Science / Social Network Analysis su *A Song of Ice and Fire*.

## Obiettivo

La versione è stata riorganizzata da una pipeline di script in un workflow notebook-based, riproducibile e question-driven.

## Struttura

```text
social_network_analysis/
├── dataset/
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_analysis.ipynb
│   ├── 04_network_construction.ipynb
│   ├── 05_centrality_analysis.ipynb
│   ├── 06_community_detection.ipynb
│   ├── 07_temporal_analysis.ipynb
│   ├── 08_house_analysis.ipynb
│   ├── 09_network_comparison.ipynb
│   ├── 10_robustness_analysis.ipynb
│   └── 11_final_analysis.ipynb
├── src/
├── results/
├── requirements.txt
└── README.md
```

## Ordine di esecuzione

Eseguire i notebook nell'ordine numerico.

Il primo notebook scarica automaticamente i cinque CSV dal repository originale se non sono presenti.

## Analisi incluse

- data quality e cleaning;
- sensitivity analysis delle soglie;
- EDA;
- costruzione delle reti weighted e undirected;
- connected components e giant component;
- degree/strength;
- closeness;
- betweenness;
- eigenvector;
- PageRank;
- correlazione tra centralità;
- Louvain;
- Girvan–Newman;
- Leiden opzionale;
- modularità;
- analisi temporale Book 1 → Book 5;
- emergenza/declino dei personaggi;
- confronto tra reti;
- rete delle casate;
- ARI e NMI;
- robustness / targeted attacks.

## Nota metodologica importante

Il peso di un arco rappresenta l'intensità della co-occorrenza nel dataset. Non deve essere automaticamente interpretato come intensità di una relazione sociale positiva.

Analogamente, "same house" non equivale necessariamente a "family", "friendship" o "alliance".

## Installazione

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

## Output

Figure e tabelle vengono salvate in `results/figures`, `results/tables` e `results/csv`.

## Riproducibilità

I grafici che dipendono da layout o community detection usano seed quando supportato.
