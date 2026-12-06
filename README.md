# 🎬 OTT Movie Recommender — taste groups, love-score badges, context and auto-cut clips

![tests](https://github.com/kshitij-kadam/ott-movie-recommender/actions/workflows/ci.yml/badge.svg)

A Netflix-style recommendation system built end to end. It covers the model, the evaluation on real data, real video
processing, a live web app and a production-style API with measured latency.

**▶ Live demo:** [huggingface.co/spaces/kshitij-kadam/ott-movie-recommender-web](https://huggingface.co/spaces/kshitij-kadam/ott-movie-recommender-web)
— pick a few movies you like and get recommendations with real posters, love-score badges and your taste groups,
adjusted for time of day and festivals.

## What it does

| Feature | How |
|---|---|
| **Taste groups** | Gaussian mixture on users' genre taste (BIC picks the number of groups). Each user is a *soft* mix of groups. |
| **Love-score badge** on each thumbnail | Σ (user's share of group k) × (how often group k loved the movie). Calibrated on a time-based split. |
| **Recommendations** | EASE item model → LightGBM LambdaMART re-ranker (two-stage). |
| **Context** | Time of day (meal-time comedy and short clips, late-night horror), festivals (Diwali, Halloween…). |
| **Auto-cut clips** | Scene detection + CLIP zero-shot moods + viewers' replay data → 20–40 s clips with a *Watch full movie* card. |
| **Personal trailers** | Different emotional trailers for different viewers (feel-good, suspense, …), with a spoiler limit. |
| **Similar-viewer timing** | Learns *when* similar viewers watch which moments and blends it with content tags. |
| **Serving** | FastAPI + FAISS: vector search for candidates → exact EASE re-scoring → context → badge. |

```mermaid
flowchart LR
  P[Your picks] --> F[FAISS vector search<br/>~200 candidates]
  F --> E[Exact EASE scores]
  E --> C[+ time / festival boost]
  C --> G[Taste groups<br/>soft membership]
  G --> L[Love-score badge]
  L --> O[Top-k with posters,<br/>'because you liked', peers]
```

## Results (all measured, real data)

### 1 · Recommendation quality — MovieLens, time-based split
| Model | NDCG@10 | Recall@10 |
|---|---|---|
| EASE | 0.1720 | 0.0788 |
| **EASE → LambdaMART two-stage** | **0.1763** | **0.0923** (+17%) |

Love-score badge: **AUC 0.715** (vs 0.696 using the movie's average rating), calibration error **3.1 pts**.

### 2 · Context — KuaiRand (randomly exposed short videos, so no feed bias)
Predicting long views with vs without time/tab context: **AUC 0.659 → 0.680**. After recalibrating on the first 3 days: **log-loss 0.2785 → 0.2749**.

### 3 · An honest negative result — KuaiRec
On KuaiRec's fully observed matrix, **popularity (NDCG 0.554) beat my validation-tuned blend (0.548)**. Exposure bias in
logged data makes popularity very hard to beat there, so I report it rather than hide it.

### 4 · Real video — Blender open movies (Elephants Dream + Tears of Steel, 23 min, 257 scenes)
* **6 mood clips**: all on scene cuts, all spoiler-safe and the right length. A mood is only cut if CLIP *really* sees it,
  so a "food" clip is skipped when there's no food on screen.
* **Personalised trailers**: different audiences got different trailers (Jaccard overlap **0.07**).
* **Similar-viewer timing + content (hybrid)** on simulated replay logs from 3,000 viewers over 8 weeks:

| Method | HitRate@3 |
|---|---|
| Content tags only | 0.182 |
| Similar viewers, no timing | 0.181 |
| Similar viewers + timing | 0.206 |
| Popularity | 0.263 |
| **Hybrid (timing + content, tuned on a validation week)** | **0.282** |

With a *new for you* slot, brand-new clips still get **0.134** HitRate (pure behaviour models give them 0).

### 5 · Serving — FastAPI + FAISS (Colab CPU, 1 worker, 3,000 movies)
| | Result |
|---|---|
| FAISS candidates contain the exact top-12 | **98%** |
| Latency, single client | **5.5 ms** p50 · 6.5 ms p95 · 8.6 ms p99 (model time 2.6 ms) |
| Throughput | **~172 requests/s** on one worker |
| Automated API tests | **7 passing** (CI on every push) |

**Scale test** on a synthetic **500,000-item** catalogue:

| Index | ms / query | recall@100 | speed-up |
|---|---|---|---|
| Flat (exact) | 26.8 | 1.000 | 1× |
| **IVF1024, nprobe 32** | **1.05** | **0.983** | **26×** |
| IVF1024, nprobe 128 | 3.03 | 1.000 | 9× |
| HNSW32, efSearch 512 | 0.91 | 0.723 | 29× |

![FAISS speed vs recall](docs/scale_benchmark.png)

IVF won clearly. HNSW with inner product on these un-normalised vectors stayed below 73% recall. I chose the index by
measured speed **and** recall, not by default.

## Repository layout
```
notebooks/
  00_Prototype_Synthetic_Data.ipynb     full idea on synthetic data (groups, badge, context, clips, app)
  01_Real_Data_Results.ipynb            MovieLens, KuaiRec, KuaiRand experiments
  02_Video_Clips_and_Trailers.ipynb     scene detection, CLIP moods, auto-cut clips, trailers, hybrid
  03_Posters_and_Model_Export.ipynb     MovieLens 25M training + TMDB posters + model files
  03b_Static_Web_App.ipynb              builds the free static web app (live demo above)
  04_FastAPI_FAISS_Service.ipynb        API, tests, load test, FAISS scale benchmark
service/        FastAPI app, tests, Dockerfile, scripts to build model files
web/            the static web app (index.html; data files are built by notebook 03b)
docs/           charts
```
All notebooks run on free Google Colab.

## Run the API
```bash
cd service
pip install -r requirements-dev.txt
python scripts/build_artifacts.py          # downloads the trained model from Hugging Face, builds the FAISS index
uvicorn app.main:app --port 8000           # Swagger docs at http://localhost:8000/docs
pytest -q tests

# or with Docker (after build_artifacts.py)
docker build -t ott-reco . && docker run -p 8000:8000 ott-reco
```
No internet? `python scripts/make_demo_artifacts.py --out artifacts` makes small synthetic model files instead. CI uses them.

```bash
curl -X POST localhost:8000/recommend -H "Content-Type: application/json" \
  -d '{"movie_ids": [356, 318, 296, 593, 2571], "hour": 23, "festival": "Halloween", "k": 5}'
```

## Tech
Python · NumPy · pandas · scikit-learn · LightGBM · PyTorch / Hugging Face Transformers (CLIP) · PySceneDetect · ffmpeg ·
FAISS · FastAPI · pytest · Docker · GitHub Actions · Hugging Face Spaces · TMDB API

## Data and credits
* MovieLens 25M — F. Maxwell Harper and Joseph A. Konstan, 2015. GroupLens licence: research and non-commercial use; the data is not included in this repo.
* KuaiRec and KuaiRand — Gao et al., Kuaishou. Used for research.
* Elephants Dream and Tears of Steel — © Blender Foundation, CC BY.
* Posters: this product uses the TMDB API but is not endorsed or certified by TMDB.

Code: MIT licence.
