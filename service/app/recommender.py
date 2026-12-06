"""Two-stage movie recommender: FAISS retrieval -> exact EASE re-scoring -> context boost -> love badge."""
import json, os, time
from functools import lru_cache
import numpy as np, pandas as pd, faiss

FESTIVALS = {
    "None": {},
    "Diwali": {"Comedy": .4, "Children": .3, "Musical": .4, "Romance": .2},
    "Christmas": {"Children": .5, "Animation": .5, "Comedy": .3},
    "Halloween": {"Horror": .8, "Thriller": .3, "Mystery": .3},
    "Valentine's Day": {"Romance": .8, "Comedy": .2},
    "Independence Day": {"War": .5, "Drama": .2},
}
POSTER = "https://image.tmdb.org/t/p/w342"


def time_boost(hour):
    if hour in (7, 8, 12, 13, 19, 20): return {"Comedy": .3, "Animation": .2}, "meal time"
    if hour >= 22 or hour <= 3: return {"Horror": .5, "Thriller": .4}, "late night"
    if 6 <= hour <= 11: return {"Documentary": .3, "Comedy": .2}, "morning"
    return {}, "none"


class Recommender:
    def __init__(self, art_dir):
        a = lambda f: os.path.join(art_dir, f)
        self.mv = pd.read_csv(a("movies.csv"))
        self.B = np.load(a("ease_B.npy")).astype(np.float32)
        self.G = dict(np.load(a("groups.npz")))
        meta = json.load(open(a("meta.json"), encoding="utf-8"))
        self.genres, self.group_names = meta["genres"], meta["group_names"]
        self.Q = np.load(a("query_vecs.npy")).astype(np.float32)       # per-movie query factors (sum over picks = user vector)
        self.index = faiss.read_index(a("items.faiss"))
        self.N = len(self.mv)
        self.IG = np.array([[g in str(s).split("|") for g in self.genres] for s in self.mv.genres], np.float32)
        self.IGn = self.IG / np.maximum(self.IG.sum(1, keepdims=True), 1)
        self.id2idx = {int(m): i for i, m in enumerate(self.mv.movieId)}
        self.titles_lower = self.mv.title.str.lower().tolist()

    # ---------- helpers ----------
    def to_idx(self, movie_ids):
        return [self.id2idx[int(m)] for m in movie_ids if int(m) in self.id2idx]

    def search(self, q, limit=10):
        q = q.lower().strip()
        hits = [i for i, t in enumerate(self.titles_lower) if q in t]
        hits.sort(key=lambda i: -self.mv.n_ratings[i])
        return [self.movie(i) for i in hits[:limit]]

    def movie(self, i):
        m = self.mv.iloc[i]; pp = m.poster_path
        return dict(movie_id=int(m.movieId), title=m.title, genres=m.genres,
                    poster=f"{POSTER}{pp}" if isinstance(pp, str) and pp else None)

    def group_proba(self, T):
        A = self.G
        Z = (np.sqrt(T) - A["sc_mean"]) / A["sc_scale"]; Z = (Z - A["pca_mean"]) @ A["pca_comp"].T
        lp = []
        for k in range(len(A["w"])):
            y = (Z - A["mu"][k]) @ A["prec_chol"][k]
            lp.append(np.log(A["w"][k]) - .5 * (y ** 2).sum(-1) + np.log(np.diag(A["prec_chol"][k])).sum())
        lp = np.array(lp); lp -= lp.max(); p = np.exp(lp); return p / p.sum()

    # ---------- stage 1: candidates ----------
    def candidates(self, picks, n_cand, mode):
        if mode == "exact":                                   # brute force over the whole catalogue (reference)
            s = self.B[picks].sum(0); s[picks] = -np.inf
            return np.argsort(-s)[:n_cand]
        q = self.Q[picks].sum(0, keepdims=True)
        _, I = self.index.search(q, n_cand + len(picks))
        ps = set(picks)
        return np.array([i for i in I[0] if i >= 0 and i not in ps][:n_cand], int)

    # ---------- full pipeline ----------
    def recommend(self, movie_ids, hour=21, festival="None", k=12, n_cand=200, mode="faiss"):
        t0 = time.perf_counter()
        picks = self.to_idx(movie_ids)
        if not picks: raise ValueError("none of the given movie_ids are in the catalogue")
        cand = self.candidates(picks, n_cand, mode); t1 = time.perf_counter()
        s = self.B[np.ix_(picks, cand)]                       # exact EASE contribution of each pick
        score = s.sum(0); score = (score - score.mean()) / (score.std() + 1e-9)
        tb, why = time_boost(int(hour)); fb = FESTIVALS.get(festival, {})
        boost = np.array([tb.get(g, 0) + fb.get(g, 0) for g in self.genres], np.float32)
        score = score + self.IG[cand] @ boost
        order = np.argsort(-score)[:k]; t2 = time.perf_counter()
        T = self.IGn[picks].sum(0) + 1e-3; p = self.group_proba(T / T.sum())
        top_g = int(np.argmax(p)); love = p @ self.G["g_rate"][:, cand[order]]
        items = []
        for r, j in enumerate(order):
            i = int(cand[j])
            items.append(dict(**self.movie(i), score=round(float(score[j]), 4),
                              love_badge=int(round(100 * love[r])),
                              because_you_liked=self.mv.title[picks[int(np.argmax(s[:, j]))]],
                              peers=f"{10 * self.G['g_rate'][top_g, i]:.0f} in 10 '{self.group_names[top_g]}' loved it"))
        t3 = time.perf_counter()
        return dict(items=items,
                    taste_groups=[dict(name=self.group_names[g], share=round(float(p[g]), 3)) for g in np.argsort(-p)[:3]],
                    context=dict(hour=int(hour), time_slot=why, festival=festival),
                    timing_ms=dict(retrieval=round(1e3 * (t1 - t0), 3), rerank=round(1e3 * (t2 - t1), 3),
                                   badge=round(1e3 * (t3 - t2), 3), total=round(1e3 * (t3 - t0), 3)),
                    mode=mode)

    def similar(self, movie_id, k=10):
        i = self.id2idx[int(movie_id)]
        _, I = self.index.search(self.Q[i:i + 1], 4 * k + 1)
        cand = [j for j in I[0] if j >= 0 and j != i]
        cand.sort(key=lambda j: -self.B[i, j])
        return [self.movie(j) for j in cand[:k]]
