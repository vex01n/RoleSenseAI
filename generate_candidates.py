import json, random, os

random.seed(42)

FIRST_NAMES = [
    "Aarav","Vivaan","Aditya","Vihaan","Arjun","Sai","Reyansh","Ayaan","Krishna","Ishaan",
    "Shanaya","Ananya","Diya","Anika","Priya","Riya","Shreya","Tanya","Kavya","Nisha",
    "Rahul","Rohit","Amit","Vikram","Suresh","Rajesh","Manoj","Deepak","Naveen","Kiran",
    "Pooja","Sunita","Rekha","Meena","Lakshmi","Geeta","Shalini","Divya","Swati","Asha",
    "Mohammed","Ali","Hassan","Omar","Bilal","Zaid","Imran","Tariq","Faisal","Adnan",
    "Fatima","Zara","Aisha","Sana","Hira","Nadia","Rabia","Mariam","Sara","Amina",
    "Rohan","Varun","Nikhil","Ankur","Gaurav","Shubham","Harsh","Pranav","Yash","Akash",
    "Sneha","Neha","Preeti","Simran","Kajal","Pallavi","Megha","Komal","Ritika","Jyoti",
    "Aryan","Dev","Sid","Raj","Aman","Kabir","Ishan","Neel","Parth","Dhruv",
    "Tanvi","Mahima","Aditi","Riddhi","Ruhi","Avni","Khushi","Mahi","Aashna","Ishita",
    "Liam","Noah","Ethan","Lucas","Mason","Logan","James","Oliver","Elijah","William",
    "Emma","Olivia","Ava","Sophia","Isabella","Mia","Charlotte","Amelia","Harper","Evelyn",
    "Chen","Wei","Ming","Jian","Lei","Hui","Xiao","Fang","Tao","Yang",
    "Mei","Li","Yan","Na","Xin","Juan","Ying","Zhen","Lin","Qing",
    "Carlos","Miguel","Luis","Jorge","Pedro","Ricardo","Eduardo","Fernando","Diego","Alejandro",
    "Maria","Ana","Carmen","Rosa","Elena","Isabel","Patricia","Sofia","Valentina","Camila",
    "Ravi","Suraj","Mohan","Vijay","Anil","Sanjay","Mukesh","Rakesh","Ramesh","Dinesh",
    "Usha","Vimala","Sarla","Kamla","Sudha","Radha","Manju","Lata","Sarita","Kalpana",
    "Pratik","Chirag","Vishal","Neeraj","Tarun","Himanshu","Piyush","Ritesh","Girish","Sachin",
    "Yogita","Bharti","Mamta","Seema","Renu","Rani","Pinki","Babita","Pushpa","Champa",
]

LAST_NAMES = [
    "Sharma","Verma","Patel","Singh","Kumar","Gupta","Joshi","Mehta","Shah","Nair",
    "Reddy","Rao","Pillai","Menon","Iyer","Naidu","Choudhary","Mishra","Pandey","Tiwari",
    "Khan","Ahmed","Ansari","Siddiqui","Qureshi","Sheikh","Malik","Chaudhary","Mirza","Baig",
    "Chen","Wang","Liu","Zhang","Li","Yang","Huang","Zhao","Wu","Zhou",
    "Rodriguez","Martinez","Lopez","Gonzalez","Hernandez","Perez","Torres","Flores","Rivera","Morales",
    "Johnson","Williams","Brown","Jones","Davis","Miller","Wilson","Moore","Taylor","Anderson",
    "Desai","Jain","Agrawal","Bose","Das","Roy","Ghosh","Banerjee","Mukherjee","Chatterjee",
    "Nambiar","Krishnan","Subramaniam","Venkatesh","Ramachandran","Srinivasan","Chandrasekaran","Balakrishnan","Gopalakrishnan","Natarajan",
    "Patil","Shinde","Jadhav","More","Gaikwad","Bhosale","Kulkarni","Deshpande","Chavan","Sawant",
    "Saxena","Srivastava","Tripathi","Dubey","Yadav","Chauhan","Rajput","Thakur","Rawat","Negi",
]

QUALIFICATIONS = [
    ("btech", 1.0, 0.35),
    ("mtech", 1.0, 0.10),
    ("bca",   1.0, 0.20),
    ("mca",   1.0, 0.10),
    ("bsc",   1.0, 0.10),
    ("mba",   1.0, 0.05),
    ("diploma", 0.7, 0.07),
    ("12th",  0.5, 0.03),
]

PREFERENCES = [
    "Developer", "Data Analyst", "AI/ML", "Designer", "DevOps", "Tester"
]

SKILL_POOLS = {
    "Developer": {
        "core":     ["Python","JavaScript","HTML","CSS","SQL"],
        "extended": ["React","Node.js","Django","Flask","TypeScript","Java","Spring Boot","MongoDB","Git","REST APIs","GraphQL","Express","Vue.js","Angular","PHP","Ruby","Go","Kotlin","Swift","PostgreSQL","Redis","Docker","Webpack","Tailwind CSS"],
        "bonus":    ["AWS","Azure","CI/CD","Kubernetes","Microservices","System Design","Linux"]
    },
    "Data Analyst": {
        "core":     ["SQL","Excel","Python","Tableau","Power BI"],
        "extended": ["Pandas","NumPy","Matplotlib","Seaborn","R","SPSS","Google Analytics","Looker","Data Modeling","ETL","Statistics","Pivot Tables","DAX","Power Query"],
        "bonus":    ["Machine Learning","Spark","Hadoop","Snowflake","dbt","Airflow"]
    },
    "AI/ML": {
        "core":     ["Python","Machine Learning","NumPy","Pandas","Statistics"],
        "extended": ["TensorFlow","PyTorch","Scikit-learn","Keras","NLP","Computer Vision","Deep Learning","Matplotlib","Jupyter","OpenCV","NLTK","Transformers","Feature Engineering","Model Deployment"],
        "bonus":    ["MLflow","Docker","AWS SageMaker","Azure ML","Spark","Hadoop","LangChain"]
    },
    "Designer": {
        "core":     ["Figma","Adobe XD","HTML","CSS","Wireframing"],
        "extended": ["Photoshop","Illustrator","InDesign","Sketch","InVision","Prototyping","User Research","Usability Testing","Design Systems","Typography","Color Theory","After Effects","Zeplin","Miro"],
        "bonus":    ["JavaScript","Framer","Webflow","Motion Design","3D Modeling","Blender"]
    },
    "DevOps": {
        "core":     ["Linux","Docker","AWS","Git","Bash"],
        "extended": ["Kubernetes","CI/CD","Terraform","Ansible","Jenkins","GitHub Actions","Azure DevOps","Prometheus","Grafana","Nginx","Helm","ArgoCD","HashiCorp Vault","ELK Stack"],
        "bonus":    ["Python","Go","Microservices","Site Reliability","Chaos Engineering","Cloud Security"]
    },
    "Tester": {
        "core":     ["Manual Testing","Selenium","SQL","Test Cases","Bug Reporting"],
        "extended": ["Postman","JIRA","TestNG","JUnit","Cucumber","Cypress","REST Assured","Appium","Performance Testing","API Testing","Load Testing","Test Automation","BDD","TDD"],
        "bonus":    ["Python","Java","CI/CD","Docker","Security Testing","Accessibility Testing"]
    },
}

COMPANIES = [
    "TCS","Infosys","Wipro","HCL Technologies","Tech Mahindra","Cognizant","Accenture",
    "IBM","Capgemini","Mphasis","L&T Infotech","Hexaware","NIIT Technologies","Mastek",
    "Persistent Systems","Zensar","Mindtree","Mphasis","Cyient","Geometric",
    "Freshworks","Zoho","Razorpay","CRED","Meesho","Dream11","Swiggy","Zomato",
    "Ola","PhonePe","PolicyBazaar","Paytm","BrowserStack","Postman","Unacademy",
    "Google India","Microsoft India","Amazon India","Adobe","SAP Labs","Oracle",
    "Qualcomm","Intel","Cisco","VMware","Salesforce","Workday","ServiceNow",
    "JPMorgan","Goldman Sachs","Barclays","Deutsche Bank","HSBC","Citibank",
    "Deloitte","PwC","EY","KPMG","McKinsey Digital","BCG Gamma","Mu Sigma",
    "InMobi","Pubmatic","MoEngage","CleverTap","Clevertap","Locus","Dunzo",
    "Byju's","Vedantu","Toppr","Simplilearn","upGrad","Great Learning",
    "Flipkart","Myntra","Nykaa","Ajio","BigBasket","Udaan","B2B Commerce",
    "Juspay","Setu","Open Financial","Smallcase","Groww","Zerodha","Angel One",
    "Startups Ltd","DataTech","CloudBase","AI Innovations","WebCraft","DevForge",
    "NexGen Systems","Pixel Dynamics","Code Labs","DataBridge","SmartStack",
]

PLACED_JOBS = {
    "Developer":    ["Python Developer","Full Stack Developer","Frontend Developer","Backend Developer","React Developer","Java Developer","Node.js Developer","Android Developer","iOS Developer","Software Engineer"],
    "Data Analyst": ["Data Analyst","Business Analyst","BI Analyst","Power BI Analyst","Tableau Developer","SQL Developer","Data Engineer","Analytics Engineer"],
    "AI/ML":        ["ML Engineer","Data Scientist","AI Engineer","NLP Engineer","Computer Vision Engineer","Research Engineer","Deep Learning Engineer"],
    "Designer":     ["UI/UX Designer","Product Designer","Visual Designer","Interaction Designer","Graphic Designer","UX Researcher"],
    "DevOps":       ["DevOps Engineer","Cloud Engineer","SRE","Platform Engineer","Infrastructure Engineer","Systems Engineer"],
    "Tester":       ["Software Tester","QA Engineer","Automation Engineer","Test Lead","Performance Tester","SDET"],
}

OUTCOMES = [1.0, 1.0, 1.0, 0.9, 0.9, 0.8, 0.8, 0.7, 0.6]

def generate_skills(preference, qual_weight):
    pool = SKILL_POOLS[preference]
    n_core     = max(1, int(len(pool["core"]) * random.uniform(0.4, 1.0)))
    n_extended = random.randint(0, min(8, int(qual_weight * 6)))
    n_bonus    = random.randint(0, 2) if qual_weight >= 0.7 else 0

    skills  = random.sample(pool["core"], n_core)
    skills += random.sample(pool["extended"], min(n_extended, len(pool["extended"])))
    if n_bonus:
        skills += random.sample(pool["bonus"], min(n_bonus, len(pool["bonus"])))

    # Cross-domain sprinkle (realistic)
    if random.random() < 0.25:
        other_pref = random.choice([p for p in PREFERENCES if p != preference])
        cross = random.sample(SKILL_POOLS[other_pref]["core"], 1)
        skills += cross

    return list(dict.fromkeys(skills))  # deduplicate preserving order

def pick_weighted(options_weights):
    opts = [o for o, _, _ in options_weights]
    weights = [w for _, _, w in options_weights]
    return random.choices(opts, weights=weights, k=1)[0]

users = []
for i in range(1000):
    fn = random.choice(FIRST_NAMES)
    ln = random.choice(LAST_NAMES)
    name = f"{fn} {ln[0]}."

    qual    = pick_weighted(QUALIFICATIONS)
    qual_w  = dict((q, w) for q, w, _ in QUALIFICATIONS)[qual]
    pref    = random.choice(PREFERENCES)
    skills  = generate_skills(pref, qual_w)
    placed  = random.choice(PLACED_JOBS[pref])
    outcome = random.choice(OUTCOMES)

    users.append({
        "name":          name,
        "skills":        skills,
        "qualification": qual,
        "preference":    pref,
        "placed":        placed,
        "outcome":       outcome,
    })

out = "/home/claude/rolesense/data/past_users.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump(users, f, indent=2)

print(f"Generated {len(users)} candidates")
print(f"Qualifications: { {q: sum(1 for u in users if u['qualification']==q) for q in set(u['qualification'] for u in users)} }")
print(f"Preferences: { {p: sum(1 for u in users if u['preference']==p) for p in PREFERENCES} }")
print(f"Avg skills per user: {sum(len(u['skills']) for u in users)/len(users):.1f}")
