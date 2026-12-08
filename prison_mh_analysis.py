"""
Topic 35 : Mental Health Management and De-addiction in Indian Prisons
           - Challenges and Interventions

End-to-end study: synthetic data generation -> exploration & veracity audit
-> preprocessing -> leakage-free pipeline -> data reduction & transformation
-> OLAP cube -> visualisation, hypothesis tests -> executive dashboard.

Roll No : 12413028   (used as the random seed, as required)
Run     : python prison_mh_analysis.py
Outputs : data/  figures/  outputs/  (created next to this file)
"""

import os
import sys
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import (StandardScaler, RobustScaler, MinMaxScaler,
                                   OneHotEncoder)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from analytics_utils import (ROLL_NO, set_style, section, zscore_flags, iqr_fences,
                             tukey_flags, smooth_by_binning, ecdf, haar_compress,
                             entropy_cutpoints, info_gain, eta_squared,
                             PALETTE, ACCENT, BLUE, GREY, DARK)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

np.random.seed(ROLL_NO)          # <-- University Roll Number as seed
set_style()

BASE = os.path.dirname(os.path.abspath(__file__))
DATA, FIG, OUT = (os.path.join(BASE, d) for d in ("data", "figures", "outputs"))
for d in (DATA, FIG, OUT):
    os.makedirs(d, exist_ok=True)


# =============================================================================
# STAGE 0 : PROBLEM FORMULATION (printed so it appears in the console log)
# =============================================================================
section("STAGE 0 : PROBLEM FORMULATION")
print("""Universe : all persons lodged in Indian prisons (central, district, sub, women,
           open jails) between Jan-2020 and Dec-2025, and the prisons themselves.
Sample   : 120 prisons from 15 states (5 regions); 3,600 inmate records drawn in
           proportion to each prison's population; release follow-up records
           (JSON) for inmates released during the window.
H1 : Mean depression score (PHQ-9) differs across substance-use groups.
H2 : Prison occupancy rate is positively correlated with mean PHQ-9.
H3 : Released inmates referred to a community service relapse less within 12 months.
H4 : Prisons with more mental-health staff per 1000 inmates have higher
     treatment coverage among diagnosed inmates.""")


# =============================================================================
# STAGE 1 : SYNTHETIC DATA GENERATION (three sources, deliberately messy)
# =============================================================================
section("STAGE 1 : DATA GENERATION (3 SOURCES : 2 CSV + 1 JSON)")

REGION = {
    "Uttar Pradesh": "North", "Punjab": "North", "Haryana": "North", "Delhi": "North",
    "Rajasthan": "North", "Tamil Nadu": "South", "Karnataka": "South", "Kerala": "South",
    "Telangana": "South", "Bihar": "East", "West Bengal": "East", "Odisha": "East",
    "Maharashtra": "West", "Gujarat": "West", "Madhya Pradesh": "Central",
}
STATES = list(REGION)
STATE_W = np.array([16, 6, 5, 6, 7, 7, 6, 4, 5, 9, 7, 5, 9, 5, 9], float)
STATE_W /= STATE_W.sum()

# messy spellings that the prison department file actually contains
STATE_VARIANTS = {
    "Uttar Pradesh": ["Uttar Pradesh", "UP", "U.P."], "Tamil Nadu": ["Tamil Nadu", "Tamilnadu"],
    "Odisha": ["Odisha", "Orissa"], "Delhi": ["Delhi", "NCT of Delhi"],
    "West Bengal": ["West Bengal", "W. Bengal"],
}

# ---------- Source A : prisons.csv (prison department / facility survey) ----------
N_PRISON = 120
ptype = np.random.choice(["Central", "District", "Sub", "Women", "Open"], N_PRISON,
                         p=[0.20, 0.45, 0.25, 0.05, 0.05])
state = np.random.choice(STATES, N_PRISON, p=STATE_W)
cap_mu = {"Central": 1800, "District": 700, "Sub": 180, "Women": 250, "Open": 150}
capacity = np.array([max(60, np.random.normal(cap_mu[t], cap_mu[t] * 0.3)) for t in ptype]).round()
occ = np.where(ptype == "Open", np.random.uniform(0.55, 0.95, N_PRISON),
               np.random.lognormal(np.log(1.28), 0.22, N_PRISON))
population = (capacity * occ).round()
south = np.isin(state, [s for s in STATES if REGION[s] == "South"])
psy_rate = {"Central": 1.0, "District": 0.25, "Sub": 0.05, "Women": 0.4, "Open": 0.05}
couns_rate = {"Central": 2.2, "District": 0.9, "Sub": 0.2, "Women": 1.2, "Open": 0.3}
psychiatrists = np.array([np.random.poisson(psy_rate[t] * (1.4 if s else 1)) for t, s in zip(ptype, south)])
counsellors = np.array([np.random.poisson(couns_rate[t] * (1.3 if s else 1)) for t, s in zip(ptype, south)])
med_officers = np.array([np.random.poisson({"Central": 4, "District": 2, "Sub": 0.6,
                                            "Women": 1.5, "Open": 0.5}[t]) for t in ptype])
dac_p = {"Central": 0.75, "District": 0.35, "Sub": 0.08, "Women": 0.30, "Open": 0.10}
deaddiction_centre = np.array([np.random.rand() < dac_p[t] for t in ptype]).astype(int)
telepsychiatry = (np.random.rand(N_PRISON) < np.where(south, 0.55, 0.30)).astype(int)

state_reported = [np.random.choice(STATE_VARIANTS.get(s, [s])) for s in state]
prisons = pd.DataFrame({
    "prison_code": [f"PR-{i:03d}" for i in range(1, N_PRISON + 1)],
    "state_name": state_reported, "prison_type": ptype,
    "capacity": capacity.astype(int), "population": population.astype(int),
    "psychiatrists": psychiatrists, "counsellors": counsellors,
    "medical_officers": med_officers, "deaddiction_centre": deaddiction_centre,
    "telepsychiatry": telepsychiatry,
})
prisons.to_csv(os.path.join(DATA, "prisons.csv"), index=False)

# ---------- Source B : inmates.csv (prison health record extract) ----------
N_INM = 3600
pw = population / population.sum()
pidx = np.random.choice(N_PRISON, N_INM, p=pw)
p_state, p_type, p_occ = state[pidx], ptype[pidx], occ[pidx]
p_region = np.array([REGION[s] for s in p_state])

gender = np.where(p_type == "Women", "F", np.where(np.random.rand(N_INM) < 0.035, "F", "M"))
age = (18 + np.random.gamma(2.3, 7.0, N_INM)).clip(18, 78).round()
status = np.where(np.random.rand(N_INM) < 0.75, "Undertrial", "Convict")
education = np.random.choice(["Illiterate", "Below 10th", "10th-12th", "Graduate+"],
                             N_INM, p=[0.25, 0.41, 0.22, 0.12])
months = np.where(status == "Undertrial", np.random.gamma(1.6, 7, N_INM),
                  np.random.gamma(2.2, 20, N_INM)).round(1)

subs_cats = ["No use", "Tobacco only", "Alcohol", "Cannabis", "Opioid", "Poly-substance"]
base_p = np.array([0.38, 0.22, 0.17, 0.09, 0.08, 0.06])
substance = []
for s, g in zip(p_state, gender):
    p = base_p.copy()
    if s == "Punjab":                       # well known opioid burden
        p = np.array([0.25, 0.15, 0.17, 0.08, 0.23, 0.12])
    if g == "F":
        p = np.array([0.70, 0.12, 0.07, 0.03, 0.05, 0.03])
    substance.append(np.random.choice(subs_cats, p=p / p.sum()))
substance = np.array(substance)

sub_eff = {"No use": 0, "Tobacco only": 0.8, "Alcohol": 2.2, "Cannabis": 2.5,
           "Opioid": 4.2, "Poly-substance": 5.0}
dast_mu = {"No use": 0.3, "Tobacco only": 1.2, "Alcohol": 3.8, "Cannabis": 4.6,
           "Opioid": 7.0, "Poly-substance": 7.8}
visits = np.random.poisson(np.where(p_type == "Open", 3.0, 1.8)).astype(float)
phq9 = (5.0 + np.vectorize(sub_eff.get)(substance) + 2.0 * (gender == "F")
        + 4.0 * (p_occ - 1.0) + 1.0 * (status == "Undertrial") - 0.6 * visits
        + 0.03 * months.clip(0, 60) + np.random.normal(0, 3.8, N_INM)).clip(0, 27).round()
gad7 = (0.62 * phq9 + np.random.normal(0.8, 2.2, N_INM)).clip(0, 21).round()
dast10 = (np.vectorize(dast_mu.get)(substance) + np.random.normal(0, 1.3, N_INM)).clip(0, 10).round()
psychosis = np.random.rand(N_INM) < 0.025

dx = np.full(N_INM, "No disorder", dtype=object)
mood = (phq9 >= 15) | (gad7 >= 15)
sud = dast10 >= 6
dx[mood & ~sud] = np.where(phq9[mood & ~sud] >= 15, "Depression", "Anxiety")
dx[sud & ~mood] = "SUD"
dx[sud & mood] = "Dual diagnosis"
dx[psychosis] = "Psychotic disorder"

# prison-level resources feed into screening / treatment / referral
staff_per_k = (psychiatrists + counsellors) / population * 1000
s_staff, s_dac, s_tele = staff_per_k[pidx], deaddiction_centre[pidx], telepsychiatry[pidx]
screened = (np.random.rand(N_INM) < 1 / (1 + np.exp(-(-0.4 + 0.45 * s_staff + 0.6 * s_dac)))).astype(int)
diagnosed = dx != "No disorder"
treat_p = 1 / (1 + np.exp(-(-1.3 + 0.55 * s_staff + 0.9 * screened + 0.6 * s_tele)))
on_treatment = (diagnosed & (np.random.rand(N_INM) < treat_p)).astype(int)
couns = np.random.poisson(0.5 + 2.2 * on_treatment + 0.4 * s_staff).astype(float)
in_sud = np.isin(dx, ["SUD", "Dual diagnosis"])
deadd_enrolled = (in_sud & (np.random.rand(N_INM) < 0.15 + 0.55 * s_dac)).astype(int)
deadd_completed = (deadd_enrolled & (np.random.rand(N_INM) < 0.62)).astype(int)
self_harm = (np.random.rand(N_INM) < 1 / (1 + np.exp(-(-5.2 + 0.17 * phq9 + 1.5 * psychosis)))).astype(int)
adm_year = np.random.choice(np.arange(2020, 2026), N_INM, p=[0.12, 0.14, 0.16, 0.18, 0.2, 0.2])

inmates = pd.DataFrame({
    "inmate_id": np.arange(1, N_INM + 1), "prison_no": pidx + 1, "admission_year": adm_year,
    "age": age, "gender": gender, "legal_status": status, "education": education,
    "months_in_custody": months, "substance_use": substance, "screened_at_entry": screened,
    "phq9": phq9, "gad7": gad7, "dast10": dast10, "primary_diagnosis": dx,
    "on_treatment": on_treatment, "counselling_sessions_6m": couns,
    "family_visits_pm": visits, "deaddiction_enrolled": deadd_enrolled,
    "deaddiction_completed": deadd_completed, "self_harm_incident": self_harm,
})

# --- inject real-world data problems ---
# (a) PHQ-9 is missing far more often for people who were never screened (MAR)
miss_phq = np.where(inmates.screened_at_entry == 0, np.random.rand(N_INM) < 0.30,
                    np.random.rand(N_INM) < 0.04)
inmates.loc[miss_phq, "phq9"] = np.nan
inmates.loc[np.random.rand(N_INM) < 0.03, "age"] = np.nan
inmates.loc[np.random.rand(N_INM) < 0.06, "counselling_sessions_6m"] = np.nan
inmates.loc[np.random.rand(N_INM) < 0.05, "family_visits_pm"] = np.nan
# (b) data-entry errors (outliers that are impossible values)
err = np.random.choice(N_INM, 9, replace=False)
inmates.loc[err[:4], "age"] = [999, 5, 999, 2]
inmates.loc[err[4:7], "months_in_custody"] = [9999, 1200, 8888]
inmates.loc[err[7:], "phq9"] = [99, 81]
# (c) recording noise on the visit register
inmates["family_visits_pm"] = (inmates["family_visits_pm"] + np.random.normal(0, 0.6, N_INM)).clip(0).round(1)
# (d) a handful of exact duplicate rows from a double upload
inmates = pd.concat([inmates, inmates.sample(25, random_state=ROLL_NO)], ignore_index=True)
inmates.to_csv(os.path.join(DATA, "inmates.csv"), index=False)

# ---------- Source C : release_followup.json (DMHP / NGO tracking system) ----------
released = np.random.rand(N_INM) < 0.45
followup = []
for i in np.where(released)[0]:
    tele, staff = s_tele[i], s_staff[i]
    ref_p = 1 / (1 + np.exp(-(-1.4 + 0.5 * staff + 0.8 * tele + 1.0 * deadd_completed[i] + 0.6 * on_treatment[i])))
    referred = np.random.rand() < ref_p
    ref_to = np.random.choice(["DMHP", "NGO de-addiction centre", "Govt hospital OPD"]) if referred else None
    sub_risk = {"No use": -0.9, "Tobacco only": -0.4, "Alcohol": 0.3, "Cannabis": 0.3,
                "Opioid": 0.9, "Poly-substance": 1.1}[substance[i]]
    lin = (-0.35 + sub_risk - 1.0 * referred - 0.8 * deadd_completed[i]
           + 0.05 * (phq9[i] - 8) - 0.25 * (visits[i] - 1.8) + np.random.normal(0, 0.3))
    relapse = bool(np.random.rand() < 1 / (1 + np.exp(-lin)))
    rec = {
        "inmate_ref": f"INM-{i + 1:05d}",
        "facility": prisons.prison_code[pidx[i]],
        "release": {"year": int(np.random.choice([2022, 2023, 2024, 2025])),
                    "type": str(np.random.choice(["Bail", "Acquittal", "Sentence completed"], p=[0.6, 0.15, 0.25]))},
        "linkage": {"referred": bool(referred), "referred_to": ref_to,
                    "days_to_first_contact": int(np.random.gamma(2, 6)) if referred else None},
        "outcome_12m": {"relapse": relapse,
                        "reoffended": bool(np.random.rand() < (0.30 if relapse else 0.12)),
                        # recorded AFTER the outcome -> a leakage trap
                        "followup_visits_attended": int(np.random.poisson(1 if relapse else 5))},
        "updated_on": f"2025-{np.random.randint(1, 13):02d}-{np.random.randint(1, 28):02d}",
    }
    followup.append(rec)
# duplicates with conflicting outcomes (re-entered by a different field worker)
for rec in np.random.choice(followup, 40, replace=False):
    dup = json.loads(json.dumps(rec))
    dup["outcome_12m"]["relapse"] = not dup["outcome_12m"]["relapse"]
    dup["updated_on"] = "2024-01-15"          # older entry -> should lose
    followup.append(dup)
with open(os.path.join(DATA, "release_followup.json"), "w") as f:
    json.dump(followup, f, indent=1)

print(f"prisons.csv            : {prisons.shape}")
print(f"inmates.csv            : {inmates.shape}")
print(f"release_followup.json  : {len(followup)} nested records")


# =============================================================================
# STAGE 2 : EXPLORATION OF STRUCTURED (CSV) + SEMI-STRUCTURED (JSON) DATA,
#           VERACITY AUDIT
# =============================================================================
section("STAGE 2 : EXPLORATION AND VERACITY AUDIT")
P = pd.read_csv(os.path.join(DATA, "prisons.csv"))
I = pd.read_csv(os.path.join(DATA, "inmates.csv"))
with open(os.path.join(DATA, "release_followup.json")) as f:
    raw_json = json.load(f)
F = pd.json_normalize(raw_json)          # flattens nested keys -> "linkage.referred" etc.

print("\nInmate table dtypes:\n", I.dtypes.value_counts().to_string())
print("\nJSON record example (first):\n", json.dumps(raw_json[0], indent=1)[:520])
print("\nFlattened JSON columns:", list(F.columns))

print("\n-- Veracity audit --")
audit = pd.DataFrame({
    "missing_%": (I.isna().mean() * 100).round(2),
    "n_unique": I.nunique(),
})
print(audit[audit["missing_%"] > 0].to_string())
rules = {
    "age outside 18-90": (~I.age.between(18, 90) & I.age.notna()).sum(),
    "phq9 outside 0-27": (~I.phq9.between(0, 27) & I.phq9.notna()).sum(),
    "custody > 480 months": (I.months_in_custody > 480).sum(),
    "exact duplicate rows": I.duplicated().sum(),
    "completed de-addiction but not enrolled": ((I.deaddiction_completed == 1) & (I.deaddiction_enrolled == 0)).sum(),
}
for k, v in rules.items():
    print(f"  {k:<42s}: {v}")
print(f"  distinct state spellings in prisons.csv  : {P.state_name.nunique()} (true states: 15)")
print(f"  duplicate inmate_ref in JSON             : {F.inmate_ref.duplicated().sum()}")


# =============================================================================
# STAGE 3 : PREPROCESSING
# =============================================================================
section("STAGE 3 : PREPROCESSING")

# 3.1 duplicates + impossible values -> NaN (they are errors, not real extremes)
I = I.drop_duplicates().reset_index(drop=True)
I.loc[~I.age.between(18, 90), "age"] = np.nan
I.loc[~I.phq9.between(0, 27), "phq9"] = np.nan
print(f"After de-duplication: {len(I)} inmates")

# 3.2 outlier detection on months_in_custody : Z-score vs Tukey fences
m = I.months_in_custody
z_out, t_out = zscore_flags(m), tukey_flags(m)
lo, hi = iqr_fences(m)
print(f"\nmonths_in_custody  Z>3 flags: {z_out.sum()} | Tukey flags: {t_out.sum()} "
      f"(fences {lo:.1f}, {hi:.1f})")
print("The three 9999-type entries inflate the SD so much that Z>3 catches only them.")
print("Tukey fences flag ~300 long convict sentences, which are real. So only values")
print("above 480 months (40 years) are treated as entry errors; the rest are winsorised.")
# Long convict sentences are genuine, so only the impossible ones are removed.
I.loc[I.months_in_custody > 480, "months_in_custody"] = np.nan
# winsorise the remaining extreme (genuine) values at the 99th percentile for modelling
cap99 = I.months_in_custody.quantile(0.99)
I["months_in_custody_w"] = I.months_in_custody.clip(upper=cap99)
I["months_in_custody_w"] = I.months_in_custody_w.fillna(I.months_in_custody_w.median())

# 3.3 imputation comparison on PHQ-9 (mask known values, measure RMSE)
known = I[I.phq9.notna()].copy()
mask = np.random.rand(len(known)) < 0.15
truth = known.loc[mask, "phq9"].values
cols = ["phq9", "gad7", "dast10", "family_visits_pm", "months_in_custody_w"]
test = known[cols].copy()
test.loc[mask, "phq9"] = np.nan
res = {}
res["Mean"] = np.full(mask.sum(), test.phq9.mean())
res["Median"] = np.full(mask.sum(), test.phq9.median())
# kNN: predictors are standardised so distance is not dominated by one column;
# phq9 itself stays on its own scale so the imputed value is a real score
Xs = test.copy()
for c in cols[1:]:
    Xs[c] = (Xs[c] - Xs[c].mean()) / Xs[c].std()
res["k-NN (k=7)"] = KNNImputer(n_neighbors=7).fit_transform(Xs)[mask, 0]
res["Regression"] = IterativeImputer(estimator=LinearRegression(), random_state=ROLL_NO,
                                     max_iter=10).fit_transform(test)[mask, 0]
imp_rmse = {k: float(np.sqrt(np.mean((v - truth) ** 2))) for k, v in res.items()}
print("\nPHQ-9 imputation RMSE on 15% masked known values:")
for k, v in imp_rmse.items():
    print(f"  {k:<12s} {v:6.3f}")

# Apply the best (regression) imputer to the whole PHQ-9 column for the descriptive work
fill_cols = ["phq9", "gad7", "dast10"]
I[fill_cols] = IterativeImputer(estimator=LinearRegression(), random_state=ROLL_NO).fit_transform(I[fill_cols])
I["phq9"] = I.phq9.clip(0, 27).round()
I["age"] = I.age.fillna(I.age.median())
I["counselling_sessions_6m"] = I.counselling_sessions_6m.fillna(I.counselling_sessions_6m.median())

# 3.4 noise smoothing by equal-frequency binning on the noisy visit register
fv = I.family_visits_pm.fillna(I.family_visits_pm.median())
sm_mean, bins = smooth_by_binning(fv, n_bins=8, method="mean")
sm_bound, _ = smooth_by_binning(fv, n_bins=8, method="boundary")
I["family_visits_smooth"] = sm_mean
print(f"\nVisit register: raw SD {fv.std():.3f} -> bin-mean smoothed SD {sm_mean.std():.3f}")

# 3.5 schema integration + entity/conflict resolution
state_map = {v: k for k, vs in STATE_VARIANTS.items() for v in vs}
P["state"] = P.state_name.replace(state_map)
P["region"] = P.state.map(REGION)
P["prison_no"] = P.prison_code.str.replace("PR-", "").astype(int)
P["occupancy_rate"] = P.population / P.capacity
P["mh_staff_per_1000"] = (P.psychiatrists + P.counsellors) / P.population * 1000
print(f"\nState names after resolution: {P.state.nunique()} distinct (was {P.state_name.nunique()})")

F["inmate_id"] = F.inmate_ref.str.replace("INM-", "").astype(int)
F["updated_on"] = pd.to_datetime(F.updated_on)
n_before = len(F)
F = F.sort_values("updated_on").drop_duplicates("inmate_id", keep="last")   # latest wins
print(f"Follow-up records: {n_before} -> {len(F)} after conflict resolution (latest update kept)")
F = F.rename(columns={"linkage.referred": "referred", "outcome_12m.relapse": "relapse_12m",
                      "outcome_12m.reoffended": "reoffended_12m", "release.year": "release_year",
                      "outcome_12m.followup_visits_attended": "followup_visits_attended",
                      "linkage.referred_to": "referred_to"})

D = I.merge(P[["prison_no", "prison_code", "state", "region", "prison_type", "occupancy_rate",
               "mh_staff_per_1000", "deaddiction_centre", "telepsychiatry", "population"]],
            on="prison_no", how="left", validate="many_to_one")
R = D.merge(F[["inmate_id", "referred", "referred_to", "release_year", "relapse_12m",
               "reoffended_12m", "followup_visits_attended"]], on="inmate_id", how="inner")
# check that the JSON facility agrees with the inmate's prison (entity consistency)
chk = R.merge(F[["inmate_id", "facility"]], on="inmate_id")
print(f"Facility mismatch between CSV and JSON: {(chk.facility != chk.prison_code).sum()} records")
print(f"Integrated inmate table: {D.shape}; released cohort: {R.shape}")

# 3.6 redundancy tests
r_pg, p_pg = stats.pearsonr(D.phq9, D.gad7)
r_cp, _ = stats.pearsonr(P.capacity, P.population)
ct = pd.crosstab(D.substance_use, D.primary_diagnosis)
chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
cramer = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
ct2 = pd.crosstab(D.gender, D.prison_type == "Women")
chi2b, p_b, _, _ = stats.chi2_contingency(ct2)
print(f"\nPearson r(PHQ-9, GAD-7)       = {r_pg:.3f} (p={p_pg:.1e}) -> strongly redundant")
print(f"Pearson r(capacity, population) = {r_cp:.3f} -> replace both by occupancy_rate")
print(f"Chi-square substance x diagnosis = {chi2:.1f}, dof={dof}, p={p_chi:.1e}, Cramer's V={cramer:.3f}")
print(f"Chi-square gender x women-prison = {chi2b:.1f}, p={p_b:.1e} (women's prison flag adds little)")

# 3.7 leakage-free pipeline: predict 12-month relapse after release
section("STAGE 3.7 : LEAKAGE-FREE PIPELINE (relapse within 12 months)")
num = ["age", "phq9", "dast10", "months_in_custody_w", "family_visits_pm",
       "counselling_sessions_6m", "occupancy_rate", "mh_staff_per_1000"]
cat = ["gender", "legal_status", "education", "substance_use"]
binf = ["deaddiction_completed", "referred", "telepsychiatry"]
# the raw (un-imputed) PHQ-9 is used here, so imputation happens INSIDE the CV folds
R_model = R.copy()
R_model["phq9"] = I.set_index("inmate_id").loc[R_model.inmate_id, "phq9"].values
raw_phq = pd.read_csv(os.path.join(DATA, "inmates.csv")).drop_duplicates().set_index("inmate_id")["phq9"]
R_model["phq9"] = raw_phq.reindex(R_model.inmate_id).where(lambda s: s.between(0, 27)).values
X, y = R_model[num + cat + binf], R_model.relapse_12m.astype(int)

pre = ColumnTransformer([
    ("num", Pipeline([("impute", KNNImputer(n_neighbors=5)), ("scale", RobustScaler())]), num),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ("bin", "passthrough", binf),
])
pipe = Pipeline([("prep", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=ROLL_NO)
auc_clean = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")

# (wrong way #1) preprocess the full data first, then cross-validate
Xt_full = pre.fit_transform(X)
auc_contam = cross_val_score(LogisticRegression(max_iter=2000), Xt_full, y, cv=cv, scoring="roc_auc")
# (wrong way #2) include a post-outcome variable (target leakage)
X_leak = X.assign(followup_visits_attended=R_model.followup_visits_attended)
pre_leak = ColumnTransformer(pre.transformers + [("leak", "passthrough", ["followup_visits_attended"])])
auc_leak = cross_val_score(Pipeline([("prep", pre_leak), ("clf", LogisticRegression(max_iter=2000))]),
                           X_leak, y, cv=cv, scoring="roc_auc")
print(f"Relapse rate in released cohort        : {y.mean():.3f}  (n={len(y)})")
print(f"Pipeline (fit inside folds)  ROC-AUC   : {auc_clean.mean():.3f} +/- {auc_clean.std():.3f}")
print(f"Preprocess-then-CV (contaminated) AUC  : {auc_contam.mean():.3f}")
print(f"With post-release variable (leak) AUC  : {auc_leak.mean():.3f}  <- looks great, is useless")
pipe.fit(X, y)
names = pipe.named_steps["prep"].get_feature_names_out()
coef = pd.Series(pipe.named_steps["clf"].coef_[0], index=names).sort_values()
print("\nLargest protective / risk coefficients (log-odds):")
print(pd.concat([coef.head(4), coef.tail(4)]).round(3).to_string())


# =============================================================================
# STAGE 4 : DATA REDUCTION AND TRANSFORMATION
# =============================================================================
section("STAGE 4 : DATA REDUCTION AND TRANSFORMATION")

# 4.1 PCA on the clinical + custodial profile
pca_cols = ["phq9", "gad7", "dast10", "age", "months_in_custody_w",
            "family_visits_smooth", "counselling_sessions_6m"]
Z = StandardScaler().fit_transform(D[pca_cols])
pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
k80 = int(np.argmax(np.cumsum(evr) >= 0.80) + 1)
print("PCA explained variance:", np.round(evr, 3))
print(f"Components needed for 80% variance: {k80} of {len(pca_cols)}")
load = pd.DataFrame(pca.components_[:3].T, index=pca_cols, columns=["PC1", "PC2", "PC3"]).round(2)
print(load.to_string())
pcs = pca.transform(Z)[:, :2]

# 4.2 Haar wavelet on the monthly de-addiction admissions series (64 months)
t = np.arange(64)
monthly = (210 + 1.9 * t + 18 * np.sin(2 * np.pi * t / 12)
           - 70 * ((t >= 3) & (t <= 8))                   # 2020 lockdown dip
           + np.random.normal(0, 9, 64)).round()
recon8, coeffs = haar_compress(monthly, keep=8)
recon16, _ = haar_compress(monthly, keep=16)
energy8 = np.sort(coeffs ** 2)[::-1][:8].sum() / (coeffs ** 2).sum()
rmse8 = np.sqrt(np.mean((monthly - recon8) ** 2))
rmse16 = np.sqrt(np.mean((monthly - recon16) ** 2))
print(f"\nHaar: 64 -> 8 coefficients keeps {energy8 * 100:.2f}% of energy, RMSE {rmse8:.1f}")
print(f"Haar: 64 -> 16 coefficients RMSE {rmse16:.1f}")

# 4.3 parametric numerosity reduction: 64 points -> 4 regression parameters
Xt = np.column_stack([t, np.sin(2 * np.pi * t / 12), np.cos(2 * np.pi * t / 12)])
lr = LinearRegression().fit(Xt, monthly)
r2 = lr.score(Xt, monthly)
print(f"Regression model of the series: intercept={lr.intercept_:.1f}, "
      f"coef={np.round(lr.coef_, 2)}, R^2={r2:.3f} (64 values stored as 4)")

# 4.4 k-Means on prisons (numerosity reduction: 120 prisons -> k profiles)
agg = D.groupby("prison_no").agg(sud_prev=("primary_diagnosis", lambda s: s.isin(["SUD", "Dual diagnosis"]).mean()),
                                 screening=("screened_at_entry", "mean"),
                                 mean_phq9=("phq9", "mean"))
PK = P.set_index("prison_no").join(agg, how="inner")
kcols = ["occupancy_rate", "mh_staff_per_1000", "screening", "sud_prev", "mean_phq9"]
Zk = StandardScaler().fit_transform(PK[kcols])
sil = {k: silhouette_score(Zk, KMeans(k, n_init=20, random_state=ROLL_NO).fit_predict(Zk)) for k in range(2, 7)}
best_k = max(sil, key=sil.get)
km = KMeans(best_k, n_init=20, random_state=ROLL_NO).fit(Zk)
PK["cluster"] = km.labels_
print("\nSilhouette by k:", {k: round(v, 3) for k, v in sil.items()}, "-> k =", best_k)
prof = PK.groupby("cluster")[kcols].mean().round(2)
prof["n_prisons"] = PK.cluster.value_counts().sort_index()
print(prof.to_string())

# 4.5 stratified vs simple random sampling (10%)
D["stratum"] = D.state + "|" + D.gender
true_f = (D.gender == "F").mean()
true_op = (D.substance_use == "Opioid").mean()
srs_f, str_f, srs_op, str_op = [], [], [], []
for r in range(300):
    s1 = D.sample(frac=0.10, random_state=r)
    s2 = D.groupby("stratum", group_keys=False).apply(lambda g: g.sample(frac=0.10, random_state=r))
    srs_f.append((s1.gender == "F").mean()); str_f.append((s2.gender == "F").mean())
    srs_op.append((s1.substance_use == "Opioid").mean()); str_op.append((s2.substance_use == "Opioid").mean())
print(f"\n10% samples, 300 repeats  | true female share {true_f:.4f}")
print(f"  SRS        : SD of estimate {np.std(srs_f):.4f}")
print(f"  Stratified : SD of estimate {np.std(str_f):.4f}")
print("  (gender is one of the stratifying variables, so a stratified sample reproduces it exactly)")
print(f"  Opioid share SD  SRS {np.std(srs_op):.4f}  vs stratified {np.std(str_op):.4f}")

# 4.6 outlier-robust normalisation (on raw custody months incl. genuine long sentences)
mc = D.months_in_custody.dropna().values.reshape(-1, 1)
norms = {"Min-Max": MinMaxScaler(), "Z-score": StandardScaler(), "Robust (median/IQR)": RobustScaler()}
print("\nNormalisation of months_in_custody (bulk = central 50% of rows):")
norm_out = {}
for n_, sc in norms.items():
    v = sc.fit_transform(mc).ravel()
    norm_out[n_] = v
    q1, q3 = np.percentile(v, [25, 75])
    print(f"  {n_:<20s} bulk spread (IQR) = {q3 - q1:6.3f}   max = {v.max():7.2f}")

# 4.7 supervised (entropy) discretisation of PHQ-9 w.r.t. relapse
Rr = R.copy()
cuts = entropy_cutpoints(Rr.phq9, Rr.relapse_12m.astype(int), max_bins=4)
sup_bins = pd.cut(Rr.phq9, [-np.inf, *cuts, np.inf])
eq_bins = pd.cut(Rr.phq9, 4)
clin_bins = pd.cut(Rr.phq9, [-1, 4, 9, 14, 19, 27],
                   labels=["Minimal", "Mild", "Moderate", "Mod-severe", "Severe"])
print(f"\nEntropy cut points for PHQ-9: {np.round(cuts, 1)}")
print(f"  information gain  supervised={info_gain(sup_bins, Rr.relapse_12m):.4f}  "
      f"equal-width={info_gain(eq_bins, Rr.relapse_12m):.4f}  clinical bands={info_gain(clin_bins, Rr.relapse_12m):.4f}")
print(Rr.groupby(sup_bins, observed=True).relapse_12m.agg(["count", "mean"]).round(3).to_string())


# =============================================================================
# STAGE 5 : OLAP DATA CUBE
# =============================================================================
section("STAGE 5 : OLAP CUBE  (Region > State > Prison type) x Gender x Year x Substance")
D["any_mh"] = (D.primary_diagnosis != "No disorder").astype(int)
D["sud"] = D.primary_diagnosis.isin(["SUD", "Dual diagnosis"]).astype(int)
cube = D.groupby(["region", "state", "prison_type", "gender", "admission_year", "substance_use"]).agg(
    inmates=("inmate_id", "count"), mean_phq9=("phq9", "mean"),
    screened=("screened_at_entry", "sum"), any_mh=("any_mh", "sum"), sud=("sud", "sum"))
print(f"Base cuboid cells: {len(cube)}")

roll = D.groupby("region").agg(inmates=("inmate_id", "count"), screening_pct=("screened_at_entry", "mean"),
                               mh_prev_pct=("any_mh", "mean"), sud_prev_pct=("sud", "mean"))
roll[["screening_pct", "mh_prev_pct", "sud_prev_pct"]] *= 100
print("\nROLL-UP (state -> region):\n", roll.round(1).to_string())
drill = D[D.region == "North"].groupby(["state", "prison_type"]).agg(
    inmates=("inmate_id", "count"), sud_prev_pct=("sud", "mean"))
drill["sud_prev_pct"] *= 100
print("\nDRILL-DOWN (North -> state -> prison type), first 10 rows:\n", drill.round(1).head(10).to_string())
slc = D[D.admission_year == 2024].groupby("substance_use").agg(inmates=("inmate_id", "count"),
                                                               mean_phq9=("phq9", "mean"))
print("\nSLICE (admission_year = 2024) by substance:\n", slc.round(2).to_string())
dice = D[D.region.isin(["North", "East"]) & (D.legal_status == "Undertrial") &
         D.substance_use.isin(["Opioid", "Poly-substance"])]
print(f"\nDICE (North/East, undertrial, opioid/poly): {len(dice)} inmates, "
      f"treatment coverage among diagnosed = {dice[dice.any_mh == 1].on_treatment.mean() * 100:.1f}%")
pivot = pd.pivot_table(D, index="substance_use", columns="gender", values="phq9", aggfunc="mean").round(2)
print("\nPIVOT (substance x gender, mean PHQ-9):\n", pivot.to_string())


# =============================================================================
# STAGE 6 : HYPOTHESIS TESTS
# =============================================================================
section("STAGE 6 : CORRELATION AND HYPOTHESIS TESTS")
order = ["No use", "Tobacco only", "Alcohol", "Cannabis", "Opioid", "Poly-substance"]
groups = [D.loc[D.substance_use == g, "phq9"].values for g in order]
F_stat, p_anova = stats.f_oneway(*groups)
eta2 = eta_squared(groups)
lev = stats.levene(*groups)
print(f"H1 One-way ANOVA PHQ-9 ~ substance: F={F_stat:.2f}, p={p_anova:.2e}, eta^2={eta2:.3f}")
print(f"   Levene test for equal variances: W={lev.statistic:.2f}, p={lev.pvalue:.3f}")
print("   Kruskal-Wallis (non-parametric check): H=%.1f, p=%.1e" % stats.kruskal(*groups))

r_occ, p_occ = stats.pearsonr(PK.occupancy_rate, PK.mean_phq9)
print(f"H2 Pearson r(occupancy, mean PHQ-9) across prisons = {r_occ:.3f}, p={p_occ:.2e}")

ct3 = pd.crosstab(R.referred, R.relapse_12m)
chi3, p3, _, _ = stats.chi2_contingency(ct3)
rel_ref = R.groupby("referred").relapse_12m.mean()
print(f"H3 Chi-square referral x relapse = {chi3:.2f}, p={p3:.2e}; relapse referred={rel_ref[True]:.3f}, "
      f"not referred={rel_ref[False]:.3f}")

cov = D[D.any_mh == 1].groupby("prison_no").on_treatment.mean()
PK["treat_cov"] = cov
rho, p_rho = stats.spearmanr(PK.mh_staff_per_1000, PK.treat_cov, nan_policy="omit")
print(f"H4 Spearman rho(staff per 1000, treatment coverage) = {rho:.3f}, p={p_rho:.2e}")

# care cascade numbers used in the dashboard
casc = {
    "All inmates": len(D),
    "Screened at entry": int(D.screened_at_entry.sum()),
    "Any MH / SUD condition": int(D.any_mh.sum()),
    "On treatment": int(D.on_treatment.sum()),
}
sudD = D[D.sud == 1]
print("\nCare cascade:", casc)
print(f"SUD cases: {len(sudD)} | enrolled in de-addiction {sudD.deaddiction_enrolled.mean() * 100:.1f}% "
      f"| completed {sudD.deaddiction_completed.mean() * 100:.1f}%")
print(f"Released cohort referred to community care: {R.referred.mean() * 100:.1f}%")


# =============================================================================
# STAGE 7 : FIGURES
# =============================================================================
section("STAGE 7 : FIGURES")
short = {"No use": "No use", "Tobacco only": "Tobacco", "Alcohol": "Alcohol", "Cannabis": "Cannabis",
         "Opioid": "Opioid", "Poly-substance": "Poly"}

# ---- Figure 1 : distributions ----
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
a = ax[0, 0]
a.hist(D.phq9, bins=np.arange(0, 29) - 0.5, color=BLUE, edgecolor="white", linewidth=0.4)
for c_, lab in [(5, "mild"), (10, "moderate"), (15, "mod-severe"), (20, "severe")]:
    a.axvline(c_ - 0.5, color=GREY, lw=0.6, ls=":")
    a.text(c_, a.get_ylim()[1] * 0.92, lab, fontsize=7, color=GREY)
a.set(title="PHQ-9 depression score (after imputation)", xlabel="PHQ-9 score", ylabel="Inmates")
a = ax[0, 1]
for g, col in [("M", BLUE), ("F", ACCENT)]:
    xs, ys = ecdf(D.loc[D.gender == g, "phq9"])
    a.step(xs, ys, where="post", color=col, lw=1.3)
    a.text(xs[int(len(xs) * 0.55)] + 0.6, 0.55, "Women" if g == "F" else "Men", color=col, fontsize=8)
a.axvline(10, color=GREY, lw=0.6, ls=":")
a.set(title="ECDF of PHQ-9 by gender", xlabel="PHQ-9 score", ylabel="Cumulative share")
a = ax[1, 0]
bp = a.boxplot(groups, tick_labels=[short[o] for o in order], patch_artist=True, widths=0.5,
               medianprops=dict(color=ACCENT), flierprops=dict(markersize=2, markeredgecolor=GREY))
for b in bp["boxes"]:
    b.set(facecolor="#dbe7f0", edgecolor=GREY)
a.set(title=f"PHQ-9 by substance use (ANOVA F={F_stat:.0f}, p<0.001)", ylabel="PHQ-9 score")
a = ax[1, 1]
vt = ["Central", "District", "Sub", "Women", "Open"]
vp = a.violinplot([D.loc[D.prison_type == v, "counselling_sessions_6m"] for v in vt], showmedians=True)
for b in vp["bodies"]:
    b.set(facecolor="#dbe7f0", edgecolor=GREY, alpha=1)
vp["cmedians"].set_color(ACCENT)
a.set_xticks(range(1, 6), vt)
a.set(title="Counselling sessions in last 6 months, by prison type", ylabel="Sessions")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_distributions.png"))
plt.close(fig)

# ---- Figure 2 : preprocessing ----
raw = pd.read_csv(os.path.join(DATA, "inmates.csv"))
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
a = ax[0, 0]
miss = (raw.isna().mean() * 100).sort_values()
miss = miss[miss > 0]
a.barh(miss.index, miss.values, color=BLUE)
for i_, v in enumerate(miss.values):
    a.text(v + 0.2, i_, f"{v:.1f}%", va="center", fontsize=8)
a.set(title="Missing values in raw inmate file", xlabel="% of rows")
a.grid(False)
a = ax[0, 1]
kk = list(imp_rmse)
a.bar(kk, [imp_rmse[k] for k in kk], color=[GREY, GREY, BLUE, ACCENT])
for i_, k in enumerate(kk):
    a.text(i_, imp_rmse[k] + 0.05, f"{imp_rmse[k]:.2f}", ha="center", fontsize=8)
a.set(title="PHQ-9 imputation error on masked values", ylabel="RMSE (score points)")
a = ax[1, 0]
mm = raw.months_in_custody.dropna()
mm = mm[mm < 480]
a.hist(mm, bins=60, color="#dbe7f0", edgecolor=GREY, linewidth=0.3)
l_, h_ = iqr_fences(mm)
zt = mm.mean() + 3 * mm.std()
a.axvline(h_, color=ACCENT, lw=1.2)
a.text(h_ + 3, a.get_ylim()[1] * 0.8, f"Tukey upper fence\n{h_:.0f} months", color=ACCENT, fontsize=8)
a.axvline(zt, color=DARK, lw=1, ls="--")
a.text(zt + 3, a.get_ylim()[1] * 0.5, f"Z = 3\n{zt:.0f} months", fontsize=8)
a.set(title="Months in custody (impossible entries removed)", xlabel="Months", ylabel="Inmates")
a = ax[1, 1]
o = np.argsort(fv.values, kind="stable")[::12]
a.plot(np.arange(len(o)), fv.values[o], ".", ms=3, color=GREY, label="raw")
a.plot(np.arange(len(o)), sm_mean.values[o], color=ACCENT, lw=1.5, label="smoothed by bin means")
a.plot(np.arange(len(o)), sm_bound.values[o], color=BLUE, lw=1, ls="--", label="smoothed by bin boundaries")
a.set(title="Noise smoothing of family visits (8 equal-frequency bins)",
      xlabel="Records sorted by visits (every 12th shown)", ylabel="Visits per month")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_preprocessing.png"))
plt.close(fig)

# ---- Figure 3 : reduction ----
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
a = ax[0, 0]
a.bar(range(1, len(evr) + 1), evr * 100, color="#dbe7f0", edgecolor=GREY)
a.plot(range(1, len(evr) + 1), np.cumsum(evr) * 100, "o-", color=BLUE, ms=4)
a.axhline(80, color=ACCENT, lw=0.8, ls=":")
a.text(len(evr) - 0.2, 82, "80%", color=ACCENT, fontsize=8, ha="right")
a.set(title="PCA scree plot", xlabel="Component", ylabel="% variance (bars), cumulative (line)")
a = ax[0, 1]
colmap = {"No disorder": "#c8c8c8", "SUD": BLUE, "Dual diagnosis": ACCENT, "Depression": "#d98c2b",
          "Anxiety": "#4f9a6b", "Psychotic disorder": "#8e5ba8"}
for dxn, col in colmap.items():
    mk = D.primary_diagnosis.values == dxn
    a.scatter(pcs[mk, 0], pcs[mk, 1], s=4, color=col, alpha=0.6, label=dxn, linewidths=0)
a.set(title="Inmates on first two principal components", xlabel="PC1 (psychological distress)",
      ylabel="PC2 (addiction & service contact)")
a.legend(fontsize=7, markerscale=3, loc="upper right")
a = ax[1, 0]
a.plot(monthly, color=GREY, lw=1, label="original (64 values)")
a.plot(recon8, color=ACCENT, lw=1.5, drawstyle="steps-mid", label=f"Haar, 8 coeffs (RMSE {rmse8:.0f})")
a.plot(lr.predict(Xt), color=BLUE, lw=1.2, ls="--", label=f"regression, 4 params (R²={r2:.2f})")
a.set(title="Monthly de-addiction admissions: wavelet vs regression reduction",
      xlabel="Month (Jan-2020 = 0)", ylabel="Admissions")
a.legend(fontsize=8)
a = ax[1, 1]
for c_ in range(best_k):
    sub = PK[PK.cluster == c_]
    a.scatter(sub.occupancy_rate * 100, sub.mh_staff_per_1000, s=sub.population / 40,
              color=PALETTE[c_], alpha=0.7, label=f"Cluster {c_} (n={len(sub)})")
a.set(title=f"k-Means prison profiles (k={best_k}, bubble = population)",
      xlabel="Occupancy (%)", ylabel="MH staff per 1000 inmates")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_reduction.png"))
plt.close(fig)

# ---- Figure 4 : correlation + ANOVA ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
a = ax[0]
cc = ["phq9", "gad7", "dast10", "age", "months_in_custody_w", "family_visits_smooth",
      "counselling_sessions_6m", "occupancy_rate", "mh_staff_per_1000"]
cm = D[cc].corr()
im = a.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
lbl = ["PHQ-9", "GAD-7", "DAST-10", "Age", "Custody", "Visits", "Counselling", "Occupancy", "MH staff"]
a.set_xticks(range(len(cc)), lbl, rotation=45, ha="right")
a.set_yticks(range(len(cc)), lbl)
for i_ in range(len(cc)):
    for j_ in range(len(cc)):
        a.text(j_, i_, f"{cm.iloc[i_, j_]:.2f}", ha="center", va="center", fontsize=6.5,
               color="white" if abs(cm.iloc[i_, j_]) > 0.5 else DARK)
a.grid(False)
a.set_title("Pearson correlation matrix")
a = ax[1]
means = [g.mean() for g in groups]
ci = [1.96 * g.std(ddof=1) / np.sqrt(len(g)) for g in groups]
a.errorbar(range(6), means, yerr=ci, fmt="o", color=BLUE, ecolor=GREY, capsize=3)
a.axhline(D.phq9.mean(), color=GREY, lw=0.6, ls=":")
a.text(5.3, D.phq9.mean() + 0.2, "overall", fontsize=7, color=GREY)
a.set_xticks(range(6), [short[o] for o in order])
a.set(title=f"Mean PHQ-9 with 95% CI (F={F_stat:.1f}, η²={eta2:.2f})", ylabel="PHQ-9")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_correlation_anova.png"))
plt.close(fig)

# ---- Figure 5 : executive dashboard ----
fig = plt.figure(figsize=(14, 8.8))
gs = GridSpec(3, 4, figure=fig, height_ratios=[0.22, 1, 1], hspace=0.42, wspace=0.38)
kpis = [
    (f"{D.any_mh.mean() * 100:.0f}%", "inmates with a mental-health\nor substance-use condition"),
    (f"{D.screened_at_entry.mean() * 100:.0f}%", "screened at admission"),
    (f"{(1 - D[D.any_mh == 1].on_treatment.mean()) * 100:.0f}%", "treatment gap among\ndiagnosed inmates"),
    (f"{(rel_ref[False] - rel_ref[True]) * 100:.0f} pts", "lower 12-month relapse when\nreferred to community care"),
]
for i_, (big, small) in enumerate(kpis):
    a = fig.add_subplot(gs[0, i_])
    a.axis("off")
    a.text(0, 1.0, big, va="top", fontsize=26, fontweight="bold", color=ACCENT if i_ in (2,) else DARK)
    a.text(0, 0.38, small, fontsize=9, color=GREY, va="top")
# care cascade
a = fig.add_subplot(gs[1, :2])
cas = {"All inmates": len(D), "Screened": D.screened_at_entry.sum(), "Condition present": D.any_mh.sum(),
       "On treatment": D.on_treatment.sum(), "SUD: enrolled in\nde-addiction": sudD.deaddiction_enrolled.sum(),
       "SUD: completed": sudD.deaddiction_completed.sum()}
ys = np.arange(len(cas))[::-1]
a.barh(ys, list(cas.values()), color=[GREY, GREY, BLUE, BLUE, ACCENT, ACCENT], height=0.6)
a.set_yticks(ys, list(cas.keys()))
for y_, v in zip(ys, cas.values()):
    a.text(v + 25, y_, f"{v:,}", va="center", fontsize=8)
a.set_title("Care cascade: where people drop out")
a.grid(False)
a.spines["bottom"].set_visible(False)
a.set_xticks([])
# prevalence by region (small multiple dot plot)
a = fig.add_subplot(gs[1, 2:])
rr = roll.sort_values("mh_prev_pct")
yy = np.arange(len(rr))
a.hlines(yy, rr.sud_prev_pct, rr.mh_prev_pct, color="#cccccc", lw=2)
a.plot(rr.sud_prev_pct, yy, "o", color=BLUE, label="substance-use disorder")
a.plot(rr.mh_prev_pct, yy, "o", color=ACCENT, label="any condition")
a.plot(rr.screening_pct, yy, "|", color=DARK, ms=12, mew=1.5, label="screened at entry")
a.set_yticks(yy, rr.index)
a.set_xlim(0, 75)
a.legend(fontsize=8, loc="center left", bbox_to_anchor=(0.28, 0.5))
a.set_xlabel("% of inmates")
a.set_title("Prevalence and screening coverage by region (OLAP roll-up)")
a.grid(axis="x", color="#eeeeee")
a.grid(axis="y", visible=False)
# relapse by referral x completion
a = fig.add_subplot(gs[2, :2])
sudR = R[R.primary_diagnosis.isin(["SUD", "Dual diagnosis"])]   # people who needed de-addiction
tab = sudR.groupby(["referred", "deaddiction_completed"]).relapse_12m.mean().unstack() * 100
print("\nRelapse % among released SUD cases (rows: referred, cols: completed de-addiction):")
print(tab.round(1).to_string())
lab_x = ["Not referred", "Referred"]
w = 0.35
for j_, (comp, col) in enumerate([(0, GREY), (1, BLUE)]):
    vals = [tab.loc[False, comp], tab.loc[True, comp]]
    a.bar(np.arange(2) + (j_ - 0.5) * w, vals, w, color=col,
          label="completed de-addiction" if comp else "did not complete")
    for k_, v in enumerate(vals):
        a.text(k_ + (j_ - 0.5) * w, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
a.set_xticks([0, 1], lab_x)
a.set(ylabel="% relapsed within 12 months", title="Inmates with SUD after release: relapse by continuity of care")
a.legend(fontsize=8, loc="upper right")
# staff vs treatment coverage
a = fig.add_subplot(gs[2, 2:])
a.scatter(PK.mh_staff_per_1000, PK.treat_cov * 100, s=14, color=BLUE, alpha=0.7, linewidths=0)
okk = PK[["mh_staff_per_1000", "treat_cov"]].dropna()
b1, b0 = np.polyfit(okk.mh_staff_per_1000, okk.treat_cov * 100, 1)
xx = np.linspace(0, okk.mh_staff_per_1000.max(), 20)
yfit = np.clip(b0 + b1 * xx, 0, 100)
a.plot(xx, yfit, color=ACCENT, lw=1.2)
a.text(xx[-1], yfit[-1] - 6, f"Spearman ρ = {rho:.2f}", color=ACCENT, fontsize=8, ha="right")
a.set_ylim(-5, 108)
a.set(xlabel="Psychiatrists + counsellors per 1000 inmates", ylabel="% diagnosed on treatment",
      title="Staffing drives treatment coverage (each dot = a prison)")
fig.suptitle("Prison Mental Health & De-addiction: Executive Dashboard (synthetic data, seed 12413028)",
             fontsize=13, fontweight="bold", x=0.01, ha="left", y=0.955)
fig.savefig(os.path.join(FIG, "fig5_executive_dashboard.png"), bbox_inches="tight")
plt.close(fig)

# save cleaned / integrated data for reuse
D.to_csv(os.path.join(DATA, "integrated_inmates_clean.csv"), index=False)
PK.to_csv(os.path.join(DATA, "prison_profiles_clustered.csv"))
print("Saved figures:", sorted(os.listdir(FIG)))
print("Done.")
