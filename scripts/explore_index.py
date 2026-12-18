"""Look inside the Chroma index: records, nearest neighbours, and a 2-D picture of the vectors.

Run:  PYTHONPATH=src python scripts/explore_index.py ["your question here"]

Everything runs locally. The plot is saved to experiments/figures/index_pca.png.

What to look for:
  - Section 2: each chunk's nearest neighbours should be about the same topic.
  - Section 3: the query's nearest chunks should match its meaning, not just its words.
  - Section 4: points should group by source type (fda / pdf / pubmed) and by section.
    PCA keeps only the two directions with the most variation, so overlap in the picture
    does not prove the vectors are close. Treat the plot as a rough map.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

from rag import config as C  # noqa: E402
from rag.embed import BgeSmallEmbedder  # noqa: E402
from rag.index import INDEX_DIR, open_index  # noqa: E402

FIG_DIR = C.ROOT / "experiments" / "figures"
QUERY = " ".join(sys.argv[1:]) or "overall survival hazard ratio in the phase 3 trial"


def short(text: str, n: int = 110) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def main() -> None:
    embedder = BgeSmallEmbedder()
    col = open_index(INDEX_DIR, embedder)

    # 1. Records
    print("== 1. Index contents")
    print(f"chunks: {col.count()}   metadata: {col.metadata}")
    data = col.get(include=["embeddings", "metadatas", "documents"])
    ids, vecs = data["ids"], np.asarray(data["embeddings"], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1)
    print(f"vector shape: {vecs.shape}   norm min {norms.min():.4f} max {norms.max():.4f}")
    print(f"NaN values: {int(np.isnan(vecs).sum())}")
    print("first record:")
    first = col.get(ids=[ids[0]], include=["embeddings", "metadatas", "documents"])
    print(f"  id:       {first['ids'][0]}")
    print(f"  metadata: {first['metadatas'][0]}")
    print(f"  text:     {short(first['documents'][0])}")
    print(f"  vector:   {np.round(np.asarray(first['embeddings'][0])[:6], 4)} ... (384 values)")

    # 2. Nearest neighbours of a stored chunk, looked up by id
    print("\n== 2. Nearest neighbours of one chunk (excluding itself)")
    pick = ids[len(ids) // 2]
    idx = {i: k for k, i in enumerate(ids)}
    res = col.query(query_embeddings=[vecs[idx[pick]].tolist()], n_results=6)
    print(f"query chunk: {pick}  section={data['metadatas'][idx[pick]]['section']}")
    print(f"  text: {short(data['documents'][idx[pick]])}")
    for cid, meta, dist, doc in zip(
        res["ids"][0], res["metadatas"][0], res["distances"][0], res["documents"][0]
    ):
        if cid == pick:
            continue
        print(f"  dist {dist:.3f}  {cid}  section={meta['section']}")
        print(f"      {short(doc)}")

    # 3. A free-text question, embedded with the same model
    print(f"\n== 3. Nearest chunks to a question: {QUERY!r}")
    q = embedder.encode([QUERY]).tolist()
    res = col.query(query_embeddings=q, n_results=5)
    for cid, meta, dist, doc in zip(
        res["ids"][0], res["metadatas"][0], res["distances"][0], res["documents"][0]
    ):
        print(f"  dist {dist:.3f}  {cid}  section={meta['section']}")
        print(f"      {short(doc)}")

    # 4. 2-D picture
    print("\n== 4. PCA plot")
    rng = np.random.default_rng(C.SEED)
    sample = rng.choice(len(ids), size=min(4000, len(ids)), replace=False)
    xy = PCA(n_components=2, random_state=C.SEED).fit_transform(vecs[sample])
    metas = [data["metadatas"][i] for i in sample]
    src = [m["doc_id"].split(":")[0] for m in metas]
    sec = [m["section"] for m in metas]

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, labels, title in [
        (axes[0], src, "coloured by source type"),
        (axes[1], sec, "coloured by section label (top 6, rest grey)"),
    ]:
        if title.startswith("coloured by section"):
            top = {s for s, _ in Counter(labels).most_common(6)}
            labels = [s if s in top else "other" for s in labels]
        for lab in sorted(set(labels)):
            mask = np.array([l == lab for l in labels])
            ax.scatter(xy[mask, 0], xy[mask, 1], s=6, alpha=0.5, label=f"{lab} ({mask.sum()})")
        ax.set_title(f"Chroma index, PCA of {len(sample)} chunks: {title}")
        ax.legend(markerscale=3, fontsize=8)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.tight_layout()
    out = FIG_DIR / "index_pca.png"
    fig.savefig(out, dpi=130)
    print(f"saved {out}")
    print(f"explained variance by the 2 components: {PCA(2).fit(vecs[sample]).explained_variance_ratio_.sum():.1%}")


if __name__ == "__main__":
    main()
