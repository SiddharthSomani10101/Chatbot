"""Draw the HNSW layers of the knowledge base, and how one search walks down them.

Put this file in the backend folder, then:
    pip install faiss-cpu matplotlib
    python hnsw_view.py "How many sick leave days do I get?"

Chroma does not let you read its layers, so this takes the same chunk vectors out of
Chroma and builds an HNSW graph from them with the same settings (M=16,
ef_construction=100) using FAISS. Which chunk lands on which layer is random, so
Chroma's own graph will not be identical, but it works the same way.
"""

import os
import sys
from pathlib import Path

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PERSIST_DIRECTORY = REPOSITORY_ROOT / "vectorstore"
COLLECTION_NAME = "policy_documents"
EXCEL_OUTPUT_PATH = REPOSITORY_ROOT / "hnsw_chunks.xlsx"


def get_index() -> tuple[Chroma, OpenAIEmbeddings]:
    """Open the existing policy Chroma collection and its embedding model."""
    load_dotenv(REPOSITORY_ROOT / ".env")
    api_key = os.getenv("API_KEY")
    if not api_key:
        raise RuntimeError(f"API_KEY is missing from {REPOSITORY_ROOT / '.env'}")

    embeddings = OpenAIEmbeddings(api_key=api_key)
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIRECTORY),
        collection_metadata={"hnsw:space": "l2"},
    )
    return store, embeddings


M, EF_CONSTRUCTION = 16, 100
question = sys.argv[1] if len(sys.argv) > 1 else "How to claim for ovetime work ? "

# 1. The same vectors the app searches
store, embeddings = get_index()
if not store.get(include=["metadatas"])["ids"]:
    from rag.read_policy_documents import main

    main()
    store, embeddings = get_index()

data = store.get(include=["embeddings", "metadatas", "documents"])
vectors = np.array(data["embeddings"], dtype="float32")
faiss.normalize_L2(vectors)  # so inner product = cosine similarity
names = [
    " > ".join(
        str(metadata[key])
        for key in ("policy", "section", "subsection")
        if metadata.get(key)
    )
    for metadata in data["metadatas"]
]

# 2. Build the HNSW graph
graph = faiss.IndexHNSWFlat(vectors.shape[1], M, faiss.METRIC_INNER_PRODUCT)
graph.hnsw.efConstruction = EF_CONSTRUCTION
graph.add(vectors)
levels = faiss.vector_to_array(graph.hnsw.levels)  # 1 = bottom layer only
neighbors = faiss.vector_to_array(graph.hnsw.neighbors)
offsets = faiss.vector_to_array(graph.hnsw.offsets)
top = int(levels.max()) - 1

def links(node, layer):
    start = offsets[node] + graph.hnsw.cum_nb_neighbors(layer)
    end = offsets[node] + graph.hnsw.cum_nb_neighbors(layer + 1)
    return [int(n) for n in neighbors[start:end] if n >= 0]


def highest_layer(node: int) -> int:
    return int(levels[node]) - 1


layer_1_nodes = [int(node) for node in np.flatnonzero(levels > 1)]
layer_0_nodes = [int(node) for node in np.flatnonzero(levels > 0)]

layer_1_chunks = pd.DataFrame(
    [
        {"Chunk Number": node, "Heading": names[node]}
        for node in layer_1_nodes
    ]
)

all_connections = pd.DataFrame(
    [
        {
            "Source Chunk Number": source_node,
            "Source Heading": names[source_node],
            "Connected Chunk Number": connected_node,
            "Connected Heading": names[connected_node],
            "Connected At Layer": connection_layer,
            "Connected Chunk Highest Layer": highest_layer(connected_node),
        }
        for source_node in layer_1_nodes
        for connection_layer in (1, 0)
        for connected_node in links(source_node, connection_layer)
    ]
)

layer_0_chunks = pd.DataFrame(
    [
        {"Chunk Number": node, "Heading": names[node]}
        for node in layer_0_nodes
    ]
)

with pd.ExcelWriter(EXCEL_OUTPUT_PATH, engine="openpyxl") as writer:
    layer_1_chunks.to_excel(writer, sheet_name="Layer 1 Chunks", index=False)
    all_connections.to_excel(
        writer,
        sheet_name="All Connections",
        index=False,
    )
    layer_0_chunks.to_excel(writer, sheet_name="Layer 0 Chunks", index=False)

print(f"Saved {EXCEL_OUTPUT_PATH}")


# 3. Walk down the layers for the question: keep moving to a closer neighbour
query = np.array([embeddings.embed_query(question)], dtype="float32")
faiss.normalize_L2(query)
similarity = vectors @ query[0]
current = int(graph.hnsw.entry_point)
paths = {}
for layer in range(top, -1, -1):
    path = [current]
    while True:
        best = max(links(current, layer), key=lambda n: similarity[n], default=current)
        if similarity[best] <= similarity[current]:
            break
        current = best
        path.append(current)
    paths[layer] = path
    print(f"Layer {layer}: {int((levels > layer).sum())} chunks")
    for node in path:
        print(f"    {similarity[node]:.3f}  {names[node]}")

# The red path keeps only one candidate, so it can stop early. A real search keeps many
# candidates on the bottom layer (ef_search=100) and returns the best of them.
graph.hnsw.efSearch = 100
scores, ids = graph.search(query, 5)
print("Top 5 results:")
for score, node in zip(scores[0], ids[0]):
    print(f"    {score:.3f}  {names[node]}")

# 4. Draw one picture per layer (positions are the vectors squeezed to 2D)
centered = vectors - vectors.mean(axis=0)
xy = centered @ np.linalg.svd(centered, full_matrices=False)[2][:2].T

fig, axes = plt.subplots(top + 1, 1, figsize=(9, 6 * (top + 1)), squeeze=False)
for ax, layer in zip(axes[:, 0], range(top, -1, -1)):
    nodes = np.flatnonzero(levels > layer)
    for a in nodes:
        for b in links(a, layer):
            ax.plot(*xy[[a, b]].T, color="grey", linewidth=0.3, alpha=0.25 if layer == 0 else 0.7, zorder=1)
    ax.scatter(*xy[nodes].T, s=12 if layer == 0 else 40, zorder=2)
    ax.plot(*xy[paths[layer]].T, "-o", color="red", linewidth=2, zorder=3, label="search path")
    ax.scatter(*xy[paths[layer][-1]], s=200, marker="*", color="black", zorder=4, label="end of path")
    if layer == 0:
        ax.scatter(*xy[ids[0][0]], s=200, marker="*", color="green", zorder=5, label="top result")
    ax.set_title(f"Layer {layer}: {len(nodes)} chunks")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend()
fig.suptitle(f"HNSW layers. Question: {question}")
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig("hnsw_layers.png", dpi=120)
print("Saved hnsw_layers.png")
