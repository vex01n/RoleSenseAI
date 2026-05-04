# Role Sense AI — Setup Guide

## Project Structure

```
role_sense_ai/
├── app.py               ← Flask backend (all ML logic lives here)
├── generate_models.py   ← Run once to create .pkl files and seed data
├── index.html           ← Frontend (open in browser)
├── requirements.txt     ← Python dependencies
├── models/              ← Auto-created by generate_models.py
│   ├── knn_model.pkl    ← Trained KNN (scikit-learn NearestNeighbors)
│   └── mlb.pkl          ← MultiLabelBinarizer (skill vocabulary)
└── data/                ← Auto-created by generate_models.py
    ├── past_users.json  ← Training data (grows with feedback)
    ├── jobs_db.json     ← Cached jobs (refreshed on each match call)
    └── feedback.json    ← User feedback log
```

---

## Setup Steps

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the ML models and seed data (run once)
```bash
python generate_models.py
```
This creates:
- `models/knn_model.pkl` — trained KNN model
- `models/mlb.pkl`       — skill vectorizer
- `data/past_users.json` — 20 seed users for training
- `data/jobs_db.json`    — 15 local fallback jobs

### 3. Start the Flask backend
```bash
python app.py
```
Server runs at: http://localhost:5000

### 4. Open the frontend
Simply open `index.html` in your browser (double-click it, or use Live Server in VS Code).

---

## Live Job APIs (Free, No API Key Required)

| Source     | Endpoint                                   | Notes                          |
|------------|--------------------------------------------|--------------------------------|
| Jobicy     | `https://jobicy.com/api/v2/remote-jobs`    | Remote jobs, filterable by tag |
| Himalayas  | `https://himalayas.app/jobs/api/search`    | Remote jobs, search by keyword |
| Arbeitnow  | `https://www.arbeitnow.com/api/job-board-api` | EU + remote tech jobs       |
| Local DB   | `data/jobs_db.json`                        | Fallback if APIs are offline   |

All three APIs are hit on every `/api/match` call. Results are merged, deduplicated, and cached to `jobs_db.json`.

---

## ML Techniques Implemented

### 1. Rule-Based Filtering
- Jobs are filtered by `qual_min` — if the user's qualification weight is below the job's minimum, the job is excluded.

### 2. Weighted Scoring (Readiness Score)
```
Score = (S × 0.5) + (Q × 0.3) + (P × 0.2)
```
- **S** = Skill match ratio (matched skills / required skills)
- **Q** = Qualification fit (user_qual_weight / job_qual_min)
- **P** = Preference match (1 if role matches, else 0)

### 3. KNN (K-Nearest Neighbors)
- User skills are encoded as binary vectors using `MultiLabelBinarizer`
- `NearestNeighbors(metric="cosine")` finds the 5 most similar past users
- Similarity = `1 - cosine_distance`

### 4. Collaborative Filtering
- Skills present in KNN neighbors but missing from the user are collected
- Each skill is scored: `score += similarity × outcome` per neighbor
- Higher score = more impact if the user learns that skill

### 5. Predictive Analysis
- For each job, checks how many KNN neighbors were placed in that same job
- Computes: `boost = Σ(similarity × outcome) / total_similarity`
- Final score = `base_score × 0.85 + boost × 0.15`

### 6. Feedback Learning
- POST `/api/feedback` with placement result
- New user data is appended to `past_users.json`
- KNN model is immediately retrained and `.pkl` files are updated

---

## API Endpoints

| Method | Endpoint            | Description                              |
|--------|---------------------|------------------------------------------|
| GET    | `/api/health`       | Health check                             |
| POST   | `/api/match`        | Main match endpoint (runs all ML)        |
| POST   | `/api/feedback`     | Submit placement, retrain KNN            |
| GET    | `/api/jobs`         | List all cached jobs                     |
| GET    | `/api/users`        | List all KNN training users              |
| POST   | `/api/refresh-jobs` | Force-refresh job DB from live APIs      |

### POST /api/match — Request Body
```json
{
  "name": "Priya Sharma",
  "skills": ["Python", "HTML", "SQL"],
  "qualification": "bca",
  "preference": "Developer"
}
```

### POST /api/feedback — Request Body
```json
{
  "name": "Priya Sharma",
  "skills": ["Python", "HTML", "SQL"],
  "qualification": "bca",
  "preference": "Developer",
  "placed_job": "Python Developer",
  "outcome": 1.0
}
```

---

## CORS Note
Flask-CORS is enabled for all origins. For production, restrict this to your frontend domain in `app.py`.
