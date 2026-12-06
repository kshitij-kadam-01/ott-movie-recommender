"""Download the trained model from the Hugging Face Space and build the FAISS index the API needs.

    python scripts/build_artifacts.py                      # from the Space
    python scripts/build_artifacts.py --src path/to/space  # from local Step 3 output

Writes to service/artifacts/: movies.csv, ease_B.npy, groups.npz, meta.json, query_vecs.npy, items.faiss
"""
import argparse, os, shutil
import numpy as np, faiss

NEED = ["movies.csv", "ease_B.npy", "groups.npz", "meta.json"]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_index(art, dim=128):
    """Factorise EASE (B ~ Q V^T) so that sum(Q[picks]) . V[movie] ~ EASE score; index V with HNSW."""
    B = np.load(os.path.join(art, "ease_B.npy")).astype(np.float32)
    U, S, Vt = np.linalg.svd(B, full_matrices=False)
    d = min(dim, len(S))
    Q = (U[:, :d] * np.sqrt(S[:d])).astype(np.float32)
    V = (Vt[:d].T * np.sqrt(S[:d])).astype(np.float32)
    np.save(os.path.join(art, "query_vecs.npy"), Q)
    index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    index.add(V)
    index.hnsw.efSearch = 128
    faiss.write_index(index, os.path.join(art, "items.faiss"))
    print(f"index: {index.ntotal:,} items x {d} dims -> {art}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="folder with the Step 3 model files (default: download from the Space)")
    ap.add_argument("--space", default="kshitij-kadam/ott-movie-recommender")
    ap.add_argument("--out", default=os.path.join(HERE, "artifacts"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    src = a.src
    if not src:
        from huggingface_hub import snapshot_download
        src = snapshot_download(a.space, repo_type="space", allow_patterns=NEED)
    for f in NEED:
        shutil.copy(os.path.join(src, f), a.out)
    build_index(a.out)
