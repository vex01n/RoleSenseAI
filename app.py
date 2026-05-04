"""
Role Sense AI - Flask Backend
FIX: Flask now serves index.html at http://localhost:5000 — zero CORS issues.

ML Techniques:
  1. Rule-Based Filtering    - eligibility by qualification
  2. Weighted Scoring        - (S*0.5) + (Q*0.3) + (P*0.2)
  3. KNN                     - cosine similarity on skill vectors
  4. Collaborative Filtering - missing skills from similar users
  5. Predictive Analysis     - placement boost from KNN neighbors
  6. Feedback Learning       - retrain model on user outcomes
"""

import os, json, pickle, logging, requests
from flask import Flask, request, jsonify, send_from_directory
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer
from datetime import datetime

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR     = os.path.join(BASE_DIR, "models")
DATA_DIR      = os.path.join(BASE_DIR, "data")
USERS_FILE    = os.path.join(DATA_DIR, "past_users.json")
JOBS_FILE     = os.path.join(DATA_DIR, "jobs_db.json")
FEEDBACK_FILE = os.path.join(DATA_DIR, "feedback.json")
KNN_MODEL     = os.path.join(MODEL_DIR, "knn_model.pkl")
MLB_MODEL     = os.path.join(MODEL_DIR, "mlb.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR,  exist_ok=True)

# Flask serves index.html at / — same origin as /api/* — no CORS needed
app = Flask(__name__, static_folder=BASE_DIR, static_url_path="")
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

QUAL_WEIGHTS = {
    "btech":1.0,"b.tech":1.0,"be":1.0,
    "mtech":1.0,"m.tech":1.0,"me":1.0,
    "mca":1.0,"bca":1.0,"bsc":1.0,"bsc cs":1.0,"mba":1.0,
    "diploma":0.7,
    "12th":0.5,"hsc":0.5,
    "10th":0.3,"ssc":0.3,
}

PAST_USERS = [
    {"name":"Amit S.",    "skills":["Python","SQL","HTML"],                           "qualification":"bca",     "preference":"Developer",    "placed":"Python Developer",     "outcome":1.0},
    {"name":"Riya M.",    "skills":["Python","Machine Learning","NumPy","Pandas"],    "qualification":"btech",   "preference":"AI/ML",        "placed":"ML Engineer",          "outcome":1.0},
    {"name":"Karan P.",   "skills":["HTML","CSS","JavaScript","React"],               "qualification":"diploma", "preference":"Developer",    "placed":"Frontend Developer",   "outcome":1.0},
    {"name":"Sneha T.",   "skills":["SQL","Excel","Tableau","Python"],                "qualification":"bca",     "preference":"Data Analyst", "placed":"Data Analyst",         "outcome":1.0},
    {"name":"Dev R.",     "skills":["Python","Django","SQL","HTML"],                  "qualification":"btech",   "preference":"Developer",    "placed":"Python Developer",     "outcome":1.0},
    {"name":"Meera K.",   "skills":["Figma","Adobe XD","HTML","CSS"],                "qualification":"diploma", "preference":"Designer",     "placed":"UI/UX Designer",       "outcome":1.0},
    {"name":"Arjun N.",   "skills":["Linux","Docker","AWS"],                         "qualification":"btech",   "preference":"DevOps",       "placed":"DevOps Engineer",      "outcome":1.0},
    {"name":"Pooja L.",   "skills":["Python","Statistics","Machine Learning"],       "qualification":"btech",   "preference":"AI/ML",        "placed":"Data Scientist",       "outcome":1.0},
    {"name":"Rahul G.",   "skills":["Python","HTML"],                                "qualification":"bca",     "preference":"Developer",    "placed":"Full Stack Developer", "outcome":0.7},
    {"name":"Nisha V.",   "skills":["Selenium","SQL","Manual Testing"],              "qualification":"diploma", "preference":"Tester",       "placed":"Software Tester",      "outcome":1.0},
    {"name":"Vikas A.",   "skills":["React","JavaScript","TypeScript"],              "qualification":"btech",   "preference":"Developer",    "placed":"React Developer",      "outcome":1.0},
    {"name":"Priti C.",   "skills":["Python","NumPy","Pandas","SQL"],                "qualification":"mca",     "preference":"Data Analyst", "placed":"Data Scientist",       "outcome":0.8},
    {"name":"Harish B.",  "skills":["Java","Spring Boot","SQL","Maven"],             "qualification":"btech",   "preference":"Developer",    "placed":"Java Developer",       "outcome":1.0},
    {"name":"Divya R.",   "skills":["CSS","HTML","Figma","JavaScript"],              "qualification":"bca",     "preference":"Designer",     "placed":"UI/UX Designer",       "outcome":0.9},
    {"name":"Saurabh K.", "skills":["AWS","Docker","Linux","Kubernetes"],            "qualification":"btech",   "preference":"DevOps",       "placed":"DevOps Engineer",      "outcome":1.0},
    {"name":"Tanvi M.",   "skills":["Python","TensorFlow","Machine Learning","NumPy"],"qualification":"mtech",  "preference":"AI/ML",        "placed":"ML Engineer",          "outcome":1.0},
    {"name":"Rohit D.",   "skills":["Node.js","JavaScript","MongoDB","Express"],     "qualification":"btech",   "preference":"Developer",    "placed":"Full Stack Developer", "outcome":1.0},
    {"name":"Anita S.",   "skills":["Excel","SQL","Tableau","Power BI"],             "qualification":"mca",     "preference":"Data Analyst", "placed":"Data Analyst",         "outcome":1.0},
    {"name":"Gaurav P.",  "skills":["Kotlin","Java","Android SDK"],                  "qualification":"btech",   "preference":"Developer",    "placed":"Android Developer",    "outcome":1.0},
    {"name":"Simran K.",  "skills":["Manual Testing","Selenium","Python"],           "qualification":"bca",     "preference":"Tester",       "placed":"Software Tester",      "outcome":0.9},
]

FALLBACK_JOBS = [
    {"id":"l1", "title":"Python Developer",     "company":"TechSoft Pvt Ltd",  "role":"Developer",    "required":["Python","SQL","Django"],                      "qual_min":1.0,"description":"Build backend APIs and services","source":"Local","apply_url":""},
    {"id":"l2", "title":"Frontend Developer",   "company":"WebWorks",          "role":"Developer",    "required":["HTML","CSS","JavaScript","React"],            "qual_min":0.7,"description":"Create responsive user interfaces","source":"Local","apply_url":""},
    {"id":"l3", "title":"Full Stack Developer", "company":"Infosys",           "role":"Developer",    "required":["Python","HTML","JavaScript","SQL"],           "qual_min":1.0,"description":"End-to-end web development","source":"Local","apply_url":""},
    {"id":"l4", "title":"Data Analyst",         "company":"DataCo Analytics",  "role":"Data Analyst", "required":["Python","SQL","Excel","Tableau"],             "qual_min":1.0,"description":"Analyse business data and generate insights","source":"Local","apply_url":""},
    {"id":"l5", "title":"ML Engineer",          "company":"AI Labs India",     "role":"AI/ML",        "required":["Python","Machine Learning","NumPy","Pandas"], "qual_min":1.0,"description":"Build and deploy ML models","source":"Local","apply_url":""},
    {"id":"l6", "title":"UI/UX Designer",       "company":"Pixel Studio",      "role":"Designer",     "required":["Figma","Adobe XD","HTML","CSS"],              "qual_min":0.7,"description":"Design user experiences","source":"Local","apply_url":""},
    {"id":"l7", "title":"Software Tester",      "company":"QualityFirst",      "role":"Tester",       "required":["Manual Testing","Selenium","SQL"],            "qual_min":0.7,"description":"Ensure software quality","source":"Local","apply_url":""},
    {"id":"l8", "title":"DevOps Engineer",      "company":"CloudSys",          "role":"DevOps",       "required":["Linux","Docker","AWS","CI/CD"],               "qual_min":1.0,"description":"Manage infrastructure and deployments","source":"Local","apply_url":""},
    {"id":"l9", "title":"React Developer",      "company":"StartupX",          "role":"Developer",    "required":["React","JavaScript","TypeScript","HTML"],     "qual_min":0.7,"description":"Build modern React applications","source":"Local","apply_url":""},
    {"id":"l10","title":"Data Scientist",       "company":"Analytics Hub",     "role":"Data Analyst", "required":["Python","Machine Learning","Statistics","SQL"],"qual_min":1.0,"description":"Extract insights from complex datasets","source":"Local","apply_url":""},
    {"id":"l11","title":"Java Developer",       "company":"Wipro",             "role":"Developer",    "required":["Java","Spring Boot","SQL","Maven"],           "qual_min":1.0,"description":"Enterprise Java application development","source":"Local","apply_url":""},
    {"id":"l12","title":"Android Developer",    "company":"MobileTech",        "role":"Developer",    "required":["Java","Kotlin","Android SDK","SQL"],          "qual_min":1.0,"description":"Build Android mobile applications","source":"Local","apply_url":""},
    {"id":"l13","title":"Node.js Developer",    "company":"WebStack",          "role":"Developer",    "required":["Node.js","JavaScript","MongoDB","Express"],   "qual_min":0.7,"description":"Backend development with Node.js","source":"Local","apply_url":""},
    {"id":"l14","title":"Power BI Analyst",     "company":"InsightCo",         "role":"Data Analyst", "required":["Power BI","Excel","SQL","Tableau"],           "qual_min":0.7,"description":"Create BI dashboards","source":"Local","apply_url":""},
    {"id":"l15","title":"Cloud Engineer",       "company":"Cloudify",          "role":"DevOps",       "required":["AWS","Azure","Docker","Kubernetes"],          "qual_min":1.0,"description":"Design and manage cloud infrastructure","source":"Local","apply_url":""},
]

def load_json(path, default):
    try:
        if os.path.exists(path):
            with open(path) as f: return json.load(f)
    except Exception as e:
        log.warning(f"load_json {path}: {e}")
    return default

def save_json(path, data):
    try:
        with open(path,"w") as f: json.dump(data, f, indent=2)
    except Exception as e:
        log.warning(f"save_json {path}: {e}")

def get_qual_weight(q): return QUAL_WEIGHTS.get(q.strip().lower(), 0.5)

def skill_match(user_low, req):
    r = req.lower()
    return any(r in u or u in r for u in user_low)

class KNNMatcher:
    def __init__(self):
        self.mlb=MultiLabelBinarizer(); self.model=NearestNeighbors(n_neighbors=10,metric="cosine"); self.users=[]
    def fit(self, users):
        self.users=users
        X=self.mlb.fit_transform([u["skills"] for u in users]).astype(float)
        self.model.set_params(n_neighbors=min(5,len(users))); self.model.fit(X)
        log.info(f"KNN fitted: {len(users)} users, {len(self.mlb.classes_)} skills")
    def find_neighbors(self, skills, k=5):
        if not self.users: return []
        vec=self.mlb.transform([skills]).astype(float)
        dists,idxs=self.model.kneighbors(vec,n_neighbors=min(k,len(self.users)))
        return [{**self.users[i],"similarity":round(max(0.0,1.0-float(d)),4)} for d,i in zip(dists[0],idxs[0])]
    def save(self):
        with open(MLB_MODEL,"wb") as f: pickle.dump(self.mlb,f)
        with open(KNN_MODEL,"wb") as f: pickle.dump(self.model,f)
    def load(self, users):
        with open(MLB_MODEL,"rb") as f: self.mlb=pickle.load(f)
        with open(KNN_MODEL,"rb") as f: self.model=pickle.load(f)
        self.users=users

def collaborative_filter(neighbors, user_low):
    scores={}
    for n in neighbors:
        for sk in n["skills"]:
            skl=sk.lower()
            if not any(skl in u or u in skl for u in user_low):
                scores.setdefault(sk,{"score":0.0,"count":0})
                scores[sk]["score"]+=n["similarity"]*n["outcome"]; scores[sk]["count"]+=1
    return sorted([{"skill":k,**v,"reason":f"Used by {v['count']} similar user(s)"} for k,v in scores.items()],key=lambda x:x["score"],reverse=True)

def placement_boost(title, neighbors):
    matched=[n for n in neighbors if n.get("placed","")==title]
    if not matched: return 0.0
    total=sum(n["similarity"] for n in neighbors) or 1.0
    return round(sum(n["similarity"]*n["outcome"] for n in matched)/total,4)

def compute_match(job, user_low, qual_val, pref, neighbors):
    req=job.get("required",[])
    matched=[r for r in req if skill_match(user_low,r)]
    missing=[r for r in req if not skill_match(user_low,r)]
    S=len(matched)/len(req) if req else 0.0
    Q=min(1.0,qual_val/max(job.get("qual_min",1.0),0.01))
    role = job.get("role", "")
    role = job.get("role", "")

    if isinstance(role, list):
        role = " ".join(map(str, role))
    elif not isinstance(role, str):
        role = str(role)

    P = 1.0 if pref and pref.lower() in role.lower() else 0.0
    # P=1.0 if pref and pref.lower() in job.get("role","").lower() else 0.0
    base=round((S*0.5)+(Q*0.3)+(P*0.2),4)
    boost=placement_boost(job.get("title",""),neighbors)
    final=round(min(1.0,base*0.85+boost*0.15),4)
    return {**{k:job.get(k,"") for k in["id","title","company","role","description","source","apply_url","geo"]},
            "required":req,"matched_skills":matched,"missing_skills":missing,
            "S":round(S,4),"Q":round(Q,4),"P":round(P,4),
            "base_score":base,"predictive_boost":boost,"final_score":final,"readiness_pct":round(final*100,1)}

KNOWN_SKILLS=["Python","JavaScript","React","Java","SQL","HTML","CSS","Docker","AWS",
              "Kubernetes","TypeScript","Node.js","Django","Flask","NumPy","Pandas",
              "Machine Learning","TensorFlow","Figma","Selenium","Linux","Git",
              "MongoDB","PostgreSQL","Excel","Tableau","Kotlin","Swift","Spring Boot",
              "Power BI","Azure","CI/CD","Ruby","PHP","Go","Rust"]

def extract_skills(text):
    found=[s for s in KNOWN_SKILLS if s.lower() in text.lower()]
    return found or ["General"]

def fetch_jobicy(tag="developer",count=15):
    try:
        r=requests.get("https://jobicy.com/api/v2/remote-jobs",params={"count":count,"tag":tag},timeout=6)
        r.raise_for_status()
        jobs=[{"id":f"jcy_{j.get('id','')}","title":j.get("jobTitle",""),"company":j.get("companyName",""),
               "role":j.get("jobIndustry","Developer"),"required":extract_skills(j.get("jobTitle","")),
               "qual_min":0.7,"description":j.get("jobExcerpt",""),"source":"Jobicy",
               "apply_url":j.get("url",""),"geo":j.get("jobGeo","Remote")} for j in r.json().get("jobs",[])]
        log.info(f"Jobicy: {len(jobs)} jobs"); return jobs
    except Exception as e:
        log.warning(f"Jobicy failed: {e}"); return []

def fetch_himalayas(query="software developer"):
    try:
        r=requests.get("https://himalayas.app/jobs/api/search",params={"q":query},timeout=6)
        r.raise_for_status()
        jobs=[{"id":f"him_{j.get('id','')}","title":j.get("title",""),"company":j.get("companyName",""),
               "role":(j.get("categories",["Developer"])[0] if j.get("categories") else "Developer"),
               "required":extract_skills(j.get("title","")),"qual_min":0.7,
               "description":(j.get("description","") or "")[:180],"source":"Himalayas",
               "apply_url":j.get("applicationLink",""),
               "geo":", ".join(j.get("locationRestrictions",[])) or "Remote"} for j in r.json().get("jobs",[])]
        log.info(f"Himalayas: {len(jobs)} jobs"); return jobs
    except Exception as e:
        log.warning(f"Himalayas failed: {e}"); return []

def fetch_arbeitnow():
    try:
        r=requests.get("https://www.arbeitnow.com/api/job-board-api",timeout=6)
        r.raise_for_status()
        jobs=[{"id":f"abn_{j.get('slug','')}","title":j.get("title",""),"company":j.get("company_name",""),
               "role":"Developer","required":extract_skills(j.get("title","")),
               "qual_min":0.7,"description":(j.get("description","") or "")[:180],
               "source":"Arbeitnow","apply_url":j.get("url",""),
               "geo":"Remote" if j.get("remote") else j.get("location","")} for j in r.json().get("data",[])[:20]]
        log.info(f"Arbeitnow: {len(jobs)} jobs"); return jobs
    except Exception as e:
        log.warning(f"Arbeitnow failed: {e}"); return []

def get_all_jobs(preference=""):
    tag=preference.lower() if preference else "developer"
    live=fetch_jobicy(tag=tag)+fetch_himalayas(query=tag)+fetch_arbeitnow()
    seen,unique=set(),[]
    for j in live+FALLBACK_JOBS:
        key=(j["title"].strip().lower(),j["company"].strip().lower())
        if key not in seen: seen.add(key); unique.append(j)
    save_json(JOBS_FILE,unique)
    log.info(f"Total jobs: {len(unique)}"); return unique

knn=KNNMatcher()

def init_models():
    users=load_json(USERS_FILE,PAST_USERS)
    if not os.path.exists(USERS_FILE): save_json(USERS_FILE,users)
    if os.path.exists(KNN_MODEL) and os.path.exists(MLB_MODEL):
        try: knn.load(users); log.info("Loaded pkl models"); return
        except Exception as e: log.warning(f"pkl load failed, retraining: {e}")
    knn.fit(users); knn.save()

init_models()

@app.route("/")
def serve_frontend():
    return send_from_directory(BASE_DIR,"index.html")

@app.route("/api/health")
def health():
    return jsonify({"status":"ok","time":datetime.utcnow().isoformat()})

@app.route("/api/match",methods=["POST"])
def match():
    try:
        body=request.get_json(force=True)
        name=(body.get("name","User") or "User").strip()
        user_skills=[s.strip() for s in body.get("skills",[]) if s.strip()]
        qual_str=body.get("qualification","").strip()
        preference=body.get("preference","").strip()
        if not user_skills: return jsonify({"error":"Please add at least one skill."}),400
        if not qual_str:    return jsonify({"error":"Please select your qualification."}),400
        qual_val=get_qual_weight(qual_str)
        user_low=[s.lower() for s in user_skills]
        neighbors=knn.find_neighbors(user_skills,k=5)
        cf_skills=collaborative_filter(neighbors,user_low)
        jobs=get_all_jobs(preference)
        eligible=[j for j in jobs if qual_val>=j.get("qual_min",0)]
        results=sorted([compute_match(j,user_low,qual_val,preference,neighbors) for j in eligible],key=lambda x:x["final_score"],reverse=True)
        cf_names=[c["skill"] for c in cf_skills]
        gap_skills=list(dict.fromkeys(s for r in results[:6] for s in r["missing_skills"]))
        roadmap,seen_rm=[],set()
        for sk in cf_names+gap_skills:
            if sk in seen_rm: continue
            seen_rm.add(sk)
            cf_entry=next((c for c in cf_skills if c["skill"]==sk),None)
            roadmap.append({"skill":sk,"jobs_unlocked":sum(1 for r in results if sk in r["missing_skills"]),
                            "cf_suggested":sk in cf_names,
                            "reason":cf_entry["reason"] if cf_entry else "Required by job listings"})
        return jsonify({"user":{"name":name,"skills":user_skills,"qualification":qual_str,"qual_weight":qual_val,"preference":preference},
                        "matches":results[:15],"neighbors":neighbors,"cf_skills":cf_skills[:10],"roadmap":roadmap[:10],
                        "stats":{"total_jobs":len(jobs),"eligible_jobs":len(eligible),
                                 "strong_matches":sum(1 for r in results if r["final_score"]>=0.5),
                                 "best_score_pct":round(results[0]["final_score"]*100,1) if results else 0}})
    except Exception as e:
        log.exception("match error"); return jsonify({"error":str(e)}),500

@app.route("/api/feedback",methods=["POST"])
def feedback():
    try:
        body=request.get_json(force=True)
        for f in ["name","skills","qualification","placed_job","outcome"]:
            if f not in body: return jsonify({"error":f"Missing: {f}"}),400
        users=load_json(USERS_FILE,PAST_USERS)
        entry={"name":body["name"],"skills":body["skills"],"qualification":body["qualification"],
               "preference":body.get("preference",""),"placed":body["placed_job"],
               "outcome":float(body["outcome"]),"added_at":datetime.utcnow().isoformat()}
        users.append(entry); save_json(USERS_FILE,users)
        knn.fit(users); knn.save()
        feedbacks=load_json(FEEDBACK_FILE,[]); feedbacks.append(entry); save_json(FEEDBACK_FILE,feedbacks)
        return jsonify({"message":"Feedback saved. Model retrained.","total_users":len(users)})
    except Exception as e:
        log.exception("feedback error"); return jsonify({"error":str(e)}),500

@app.route("/api/jobs")
def list_jobs():
    jobs=load_json(JOBS_FILE,FALLBACK_JOBS); return jsonify({"jobs":jobs,"count":len(jobs)})

@app.route("/api/users")
def list_users():
    users=load_json(USERS_FILE,PAST_USERS); return jsonify({"users":users,"count":len(users)})

@app.route("/api/refresh-jobs",methods=["POST"])
def refresh_jobs():
    pref=(request.get_json(force=True) or {}).get("preference","developer")
    jobs=get_all_jobs(preference=pref)
    return jsonify({"message":f"Refreshed. {len(jobs)} jobs loaded.","count":len(jobs)})

if __name__=="__main__":
    print("\n  Role Sense AI → http://localhost:5000\n")
    app.run(debug=True,port=5000)
