"""Make small synthetic model files (no downloads) so the tests and CI can run anywhere.

    python scripts/make_demo_artifacts.py --out artifacts
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_artifacts import build_index

GENRES = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War"]


def main(out, n=600, n_groups=4, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    g = [sorted(set(rng.choice(GENRES, rng.integers(1, 4), replace=False))) for _ in range(n)]
    pd.DataFrame(dict(movieId=np.arange(1, n + 1) * 10, tmdbId=np.arange(n) + 1000,
                      title=[f"Demo Film {i} ({1980 + i % 40})" for i in range(n)], year=[1980 + i % 40 for i in range(n)],
                      genres=["|".join(x) for x in g], poster_path=[f"/demo{i}.jpg" for i in range(n)],
                      n_ratings=rng.integers(10, 5000, n))).to_csv(os.path.join(out, "movies.csv"), index=False)
    IG = np.array([[x in gi for x in GENRES] for gi in g], np.float32)
    F = np.hstack([IG, rng.normal(0, 1, (n, 24))]).astype(np.float32)   # genre-driven item-item weights, like EASE
    B = (F @ F.T) / F.shape[1]
    np.fill_diagonal(B, 0)
    np.save(os.path.join(out, "ease_B.npy"), B.astype(np.float32))
    d, p = len(GENRES), 8
    A = np.linalg.qr(rng.normal(size=(d, d)))[0][:p]
    np.savez(os.path.join(out, "groups.npz"), sc_mean=np.full(d, .2), sc_scale=np.full(d, .2), pca_mean=np.zeros(d),
             pca_comp=A, mu=rng.normal(0, 1, (n_groups, p)), prec_chol=np.stack([np.eye(p)] * n_groups),
             w=np.full(n_groups, 1 / n_groups), g_rate=rng.uniform(.2, .9, (n_groups, n)))
    json.dump(dict(genres=GENRES, group_names=[f"Demo group {k}" for k in range(n_groups)]),
              open(os.path.join(out, "meta.json"), "w"))
    build_index(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="artifacts"); main(ap.parse_args().out)
