"""
generate_models.py
==================
Run this ONCE before starting the Flask app to:
  1. Create data/past_users.json (seed training data)
  2. Create data/jobs_db.json   (local fallback job database)
  3. Train KNN and save:
       models/knn_model.pkl
       models/mlb.pkl

Usage:
    python generate_models.py
"""

import os, json, pickle
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer

BASE_DIR   = os.path.dirname(__file__)
MODEL_DIR  = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR,  exist_ok=True)

# ── Seed past-user placement data ─────────────────────────────────────────────
PAST_USERS = [
    {"name":"Amit S.",    "skills":["Python","SQL","HTML"],                         "qualification":"bca",    "preference":"Developer",    "placed":"Python Developer",    "outcome":1.0},
    {"name":"Riya M.",    "skills":["Python","Machine Learning","NumPy","Pandas"],  "qualification":"btech",  "preference":"AI/ML",        "placed":"ML Engineer",         "outcome":1.0},
    {"name":"Karan P.",   "skills":["HTML","CSS","JavaScript","React"],             "qualification":"diploma","preference":"Developer",    "placed":"Frontend Developer",  "outcome":1.0},
    {"name":"Sneha T.",   "skills":["SQL","Excel","Tableau","Python"],              "qualification":"bca",    "preference":"Data Analyst", "placed":"Data Analyst",        "outcome":1.0},
    {"name":"Dev R.",     "skills":["Python","Django","SQL","HTML"],                "qualification":"btech",  "preference":"Developer",    "placed":"Python Developer",    "outcome":1.0},
    {"name":"Meera K.",   "skills":["Figma","Adobe XD","HTML","CSS"],              "qualification":"diploma","preference":"Designer",     "placed":"UI/UX Designer",      "outcome":1.0},
    {"name":"Arjun N.",   "skills":["Linux","Docker","AWS"],                       "qualification":"btech",  "preference":"DevOps",       "placed":"DevOps Engineer",     "outcome":1.0},
    {"name":"Pooja L.",   "skills":["Python","Statistics","Machine Learning"],     "qualification":"btech",  "preference":"AI/ML",        "placed":"Data Scientist",      "outcome":1.0},
    {"name":"Rahul G.",   "skills":["Python","HTML"],                              "qualification":"bca",    "preference":"Developer",    "placed":"Full Stack Developer","outcome":0.7},
    {"name":"Nisha V.",   "skills":["Selenium","SQL","Manual Testing"],            "qualification":"diploma","preference":"Tester",       "placed":"Software Tester",     "outcome":1.0},
    {"name":"Vikas A.",   "skills":["React","JavaScript","TypeScript"],            "qualification":"btech",  "preference":"Developer",    "placed":"React Developer",     "outcome":1.0},
    {"name":"Priti C.",   "skills":["Python","NumPy","Pandas","SQL"],              "qualification":"mca",    "preference":"Data Analyst", "placed":"Data Scientist",      "outcome":0.8},
    {"name":"Harish B.",  "skills":["Java","Spring Boot","SQL","Maven"],           "qualification":"btech",  "preference":"Developer",    "placed":"Java Developer",      "outcome":1.0},
    {"name":"Divya R.",   "skills":["CSS","HTML","Figma","JavaScript"],            "qualification":"bca",    "preference":"Designer",     "placed":"UI/UX Designer",      "outcome":0.9},
    {"name":"Saurabh K.", "skills":["AWS","Docker","Linux","Kubernetes"],          "qualification":"btech",  "preference":"DevOps",       "placed":"DevOps Engineer",     "outcome":1.0},
    {"name":"Tanvi M.",   "skills":["Python","TensorFlow","Machine Learning","NumPy"],"qualification":"mtech","preference":"AI/ML",      "placed":"ML Engineer",         "outcome":1.0},
    {"name":"Rohit D.",   "skills":["Node.js","JavaScript","MongoDB","Express"],   "qualification":"btech",  "preference":"Developer",    "placed":"Full Stack Developer","outcome":1.0},
    {"name":"Anita S.",   "skills":["Excel","SQL","Tableau","Power BI"],           "qualification":"mca",    "preference":"Data Analyst", "placed":"Data Analyst",        "outcome":1.0},
    {"name":"Gaurav P.",  "skills":["Kotlin","Java","Android SDK"],                "qualification":"btech",  "preference":"Developer",    "placed":"Android Developer",   "outcome":1.0},
    {"name":"Simran K.",  "skills":["Manual Testing","Selenium","Python"],         "qualification":"bca",    "preference":"Tester",       "placed":"Software Tester",     "outcome":0.9},
]

# ── Local fallback job database ────────────────────────────────────────────────
JOBS_DB = [
    {"id":"l1", "title":"Python Developer",     "company":"TechSoft Pvt Ltd",  "role":"Developer",    "required":["Python","SQL","Django"],                    "qual_min":1.0,"description":"Build backend APIs and services",               "source":"local","apply_url":""},
    {"id":"l2", "title":"Frontend Developer",   "company":"WebWorks",          "role":"Developer",    "required":["HTML","CSS","JavaScript","React"],          "qual_min":0.7,"description":"Create responsive user interfaces",             "source":"local","apply_url":""},
    {"id":"l3", "title":"Full Stack Developer", "company":"Infosys",           "role":"Developer",    "required":["Python","HTML","JavaScript","SQL"],         "qual_min":1.0,"description":"End-to-end web development",                   "source":"local","apply_url":""},
    {"id":"l4", "title":"Data Analyst",         "company":"DataCo Analytics",  "role":"Data Analyst", "required":["Python","SQL","Excel","Tableau"],           "qual_min":1.0,"description":"Analyse business data and generate insights",   "source":"local","apply_url":""},
    {"id":"l5", "title":"ML Engineer",          "company":"AI Labs India",     "role":"AI/ML",        "required":["Python","Machine Learning","NumPy","Pandas"],"qual_min":1.0,"description":"Build and deploy machine learning models",     "source":"local","apply_url":""},
    {"id":"l6", "title":"UI/UX Designer",       "company":"Pixel Studio",      "role":"Designer",     "required":["Figma","Adobe XD","HTML","CSS"],            "qual_min":0.7,"description":"Design beautiful user experiences",            "source":"local","apply_url":""},
    {"id":"l7", "title":"Software Tester",      "company":"QualityFirst",      "role":"Tester",       "required":["Manual Testing","Selenium","SQL"],          "qual_min":0.7,"description":"Ensure software quality and reliability",      "source":"local","apply_url":""},
    {"id":"l8", "title":"DevOps Engineer",      "company":"CloudSys",          "role":"DevOps",       "required":["Linux","Docker","AWS","CI/CD"],             "qual_min":1.0,"description":"Manage infrastructure and deployments",        "source":"local","apply_url":""},
    {"id":"l9", "title":"React Developer",      "company":"StartupX",          "role":"Developer",    "required":["React","JavaScript","TypeScript","HTML"],   "qual_min":0.7,"description":"Build modern React applications",              "source":"local","apply_url":""},
    {"id":"l10","title":"Data Scientist",       "company":"Analytics Hub",     "role":"Data Analyst", "required":["Python","Machine Learning","Statistics","SQL"],"qual_min":1.0,"description":"Extract insights from complex datasets",  "source":"local","apply_url":""},
    {"id":"l11","title":"Java Developer",       "company":"Wipro",             "role":"Developer",    "required":["Java","Spring Boot","SQL","Maven"],         "qual_min":1.0,"description":"Enterprise Java application development",       "source":"local","apply_url":""},
    {"id":"l12","title":"Android Developer",    "company":"MobileTech",        "role":"Developer",    "required":["Java","Kotlin","Android SDK","SQL"],        "qual_min":1.0,"description":"Build Android mobile applications",            "source":"local","apply_url":""},
    {"id":"l13","title":"Node.js Developer",    "company":"WebStack",          "role":"Developer",    "required":["Node.js","JavaScript","MongoDB","Express"], "qual_min":0.7,"description":"Backend development with Node.js",             "source":"local","apply_url":""},
    {"id":"l14","title":"Power BI Analyst",     "company":"InsightCo",         "role":"Data Analyst", "required":["Power BI","Excel","SQL","Tableau"],         "qual_min":0.7,"description":"Create business intelligence dashboards",       "source":"local","apply_url":""},
    {"id":"l15","title":"Cloud Engineer",       "company":"Cloudify",          "role":"DevOps",       "required":["AWS","Azure","Docker","Kubernetes"],        "qual_min":1.0,"description":"Design and manage cloud infrastructure",       "source":"local","apply_url":""},
]

# ── Train KNN ─────────────────────────────────────────────────────────────────
print("Training KNN model...")
mlb = MultiLabelBinarizer()
X   = mlb.fit_transform([u["skills"] for u in PAST_USERS]).astype(float)
k   = min(5, len(PAST_USERS))
knn = NearestNeighbors(n_neighbors=k, metric="cosine")
knn.fit(X)

print(f"  Users: {len(PAST_USERS)}")
print(f"  Unique skills in vocabulary: {len(mlb.classes_)}")
print(f"  Vocabulary: {list(mlb.classes_)}")

# ── Save PKL files ────────────────────────────────────────────────────────────
mlb_path = os.path.join(MODEL_DIR, "mlb.pkl")
knn_path = os.path.join(MODEL_DIR, "knn_model.pkl")

with open(mlb_path, "wb") as f:
    pickle.dump(mlb, f)
print(f"  Saved: {mlb_path}")

with open(knn_path, "wb") as f:
    pickle.dump(knn, f)
print(f"  Saved: {knn_path}")

# ── Save JSON data files ──────────────────────────────────────────────────────
users_path = os.path.join(DATA_DIR, "past_users.json")
jobs_path  = os.path.join(DATA_DIR, "jobs_db.json")

with open(users_path, "w") as f:
    json.dump(PAST_USERS, f, indent=2)
print(f"  Saved: {users_path}")

with open(jobs_path, "w") as f:
    json.dump(JOBS_DB, f, indent=2)
print(f"  Saved: {jobs_path}")

# ── Quick sanity test ─────────────────────────────────────────────────────────
print("\nSanity test — finding neighbors for ['Python','HTML']:")
test_skills = ["Python","HTML"]
test_vec    = mlb.transform([test_skills]).astype(float)
dists, idxs = knn.kneighbors(test_vec, n_neighbors=3)
for dist, idx in zip(dists[0], idxs[0]):
    u = PAST_USERS[idx]
    print(f"  {u['name']:15s}  sim={round(1-dist,3):.3f}  skills={u['skills']}")

print("\nAll files generated successfully!")
print("Next step: python app.py")
