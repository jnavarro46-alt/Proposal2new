"""
Repair Job Duration Prediction and Service Pattern Mining
Interactive Decision Support Dashboard for Mechanic Workload Planning
Local Automotive Repair Shops, Trento, Agusan del Sur (Capstone 1 starter)

Run with:  streamlit run app.py

NOTE: Without an uploaded CSV, the app uses SYNTHETIC DEMO DATA so the
dashboard can be previewed. Demo results are NOT real findings.
"""

import math
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Repair Workload Dashboard", layout="wide")

TARGET = "repair_duration_hours"
REQUIRED_COLUMNS = [
    "job_id", "date_received", "vehicle_type", "service_category",
    "services_list", "parts_used", "complexity_level", "mechanic_code",
    "mechanic_experience", "queue_at_arrival", TARGET,
]
CAT_COLS = ["vehicle_type", "vehicle_age_band", "service_category",
            "complexity_level", "mechanic_experience", "day_of_week"]
NUM_COLS = ["n_services", "n_parts", "queue_at_arrival"]
FEATURES = CAT_COLS + NUM_COLS


# ======================================================================
# Data loading and preparation
# ======================================================================
SERVICES = {  # service: (base hours, part used)
    "Oil Change": (0.6, "Engine Oil"),
    "Oil Filter Replacement": (0.3, "Oil Filter"),
    "Brake Pad Replacement": (1.5, "Brake Pads"),
    "Brake Fluid Flush": (0.8, "Brake Fluid"),
    "Tire Rotation": (0.5, None),
    "Wheel Alignment": (1.0, None),
    "Battery Replacement": (0.5, "Battery"),
    "Electrical Check": (1.8, None),
    "Engine Tune-up": (2.5, "Spark Plugs"),
    "Air Filter Replacement": (0.3, "Air Filter"),
    "Clutch Repair": (4.5, "Clutch Kit"),
    "Suspension Repair": (3.0, "Shock Absorbers"),
    "Aircon Service": (2.0, "Refrigerant"),
}
BUNDLES = {  # main service: [(add-on service, probability)]
    "Oil Change": [("Oil Filter Replacement", 0.8), ("Air Filter Replacement", 0.25)],
    "Engine Tune-up": [("Air Filter Replacement", 0.6), ("Oil Change", 0.4)],
    "Brake Pad Replacement": [("Brake Fluid Flush", 0.5), ("Tire Rotation", 0.2)],
    "Suspension Repair": [("Wheel Alignment", 0.7)],
    "Tire Rotation": [("Wheel Alignment", 0.4)],
    "Battery Replacement": [("Electrical Check", 0.3)],
}
VEHICLE_FACTOR = {"Motorcycle": 0.7, "Sedan": 1.0, "SUV": 1.2,
                  "Pickup": 1.3, "Truck": 1.6}
COMPLEXITY_FACTOR = {"Simple": 0.85, "Moderate": 1.0, "Complex": 1.5}
AGE_FACTOR = {"0-5 yrs": 1.0, "6-10 yrs": 1.05, "11+ yrs": 1.15}
MECHANICS = {"M1": "Experienced", "M2": "Experienced",
             "M3": "Junior", "M4": "Junior"}


@st.cache_data
def make_demo_data(seed: int = 7, n_jobs: int = 400) -> pd.DataFrame:
    """Synthetic data for previewing the dashboard only."""
    rng = np.random.default_rng(seed)
    main_services = list(SERVICES)
    weights = np.array([6, 1, 3, 1, 2, 1, 2, 1, 2, 1, 0.7, 1, 1.3])
    weights = weights / weights.sum()
    start = pd.Timestamp("2026-03-02")
    rows = []
    for i in range(n_jobs):
        main = rng.choice(main_services, p=weights)
        services = [main]
        for extra, p in BUNDLES.get(main, []):
            if rng.random() < p:
                services.append(extra)
        parts = [SERVICES[s][1] for s in services if SERVICES[s][1]]
        vehicle = rng.choice(list(VEHICLE_FACTOR), p=[0.3, 0.3, 0.15, 0.15, 0.1])
        complexity = rng.choice(list(COMPLEXITY_FACTOR), p=[0.4, 0.45, 0.15])
        mech = rng.choice(list(MECHANICS))
        age = rng.choice(list(AGE_FACTOR), p=[0.4, 0.4, 0.2])
        queue = int(rng.integers(0, 6))
        base = sum(SERVICES[s][0] for s in services)
        hours = (base * VEHICLE_FACTOR[vehicle] * COMPLEXITY_FACTOR[complexity]
                 * AGE_FACTOR[age] * (1.0 if MECHANICS[mech] == "Experienced" else 1.25)
                 + 0.15 * queue + rng.normal(0, 0.3))
        rows.append({
            "job_id": f"J-{i + 1:04d}",
            "date_received": start + pd.Timedelta(days=int(rng.integers(0, 180))),
            "shop": "Shop A" if mech in ("M1", "M2") else "Shop B",
            "vehicle_type": vehicle,
            "vehicle_age_band": age,
            "service_category": main,
            "services_list": "; ".join(services),
            "parts_used": "; ".join(parts),
            "complexity_level": complexity,
            "mechanic_code": mech,
            "mechanic_experience": MECHANICS[mech],
            "queue_at_arrival": queue,
            TARGET: round(max(hours, 0.25), 2),
        })
    return pd.DataFrame(rows)


def load_data(uploaded):
    if uploaded is None:
        return make_demo_data(), True
    df = pd.read_csv(uploaded)
    df.columns = [c.strip().lower() for c in df.columns]
    if "mechanic_experience_level" in df.columns and "mechanic_experience" not in df.columns:
        df = df.rename(columns={"mechanic_experience_level": "mechanic_experience"})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"CSV is missing required columns: {', '.join(missing)}")
        st.stop()
    return df, False


def split_items(value):
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).split(";") if x.strip()]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "job_status" in d.columns:  # keep completed jobs only (drop cancelled)
        d = d[~d["job_status"].astype(str).str.strip().str.lower().eq("cancelled")].copy()
    if "shop" not in d.columns:
        d["shop"] = "All shops"
    if "vehicle_age_band" not in d.columns:
        d["vehicle_age_band"] = "Unknown"
    d["date_received"] = pd.to_datetime(d["date_received"], errors="coerce")
    d[TARGET] = pd.to_numeric(d[TARGET], errors="coerce")
    d["queue_at_arrival"] = pd.to_numeric(d["queue_at_arrival"],
                                          errors="coerce").fillna(0)
    d = d.dropna(subset=[TARGET, "date_received"]).copy()
    d["day_of_week"] = d["date_received"].dt.day_name().str[:3]
    d["service_items"] = d["services_list"].apply(split_items)
    d["part_items"] = d["parts_used"].apply(split_items)
    d["n_services"] = d["service_items"].apply(len).clip(lower=1)
    d["n_parts"] = d["part_items"].apply(len)
    for c in ["vehicle_type", "vehicle_age_band", "service_category", "complexity_level",
              "mechanic_experience", "mechanic_code", "shop"]:
        d[c] = d[c].fillna("Unknown").astype(str)
    d["week"] = d["date_received"].dt.to_period("W").dt.start_time
    return d.reset_index(drop=True)


# ======================================================================
# Regression models
# ======================================================================
class CategoryMean(BaseEstimator, RegressorMixin):
    """Baseline: average duration per service category."""

    def fit(self, X, y):
        s = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.means_ = s.groupby(X["service_category"]).mean()
        self.global_ = float(np.mean(y))
        return self

    def predict(self, X):
        return X["service_category"].map(self.means_).fillna(self.global_).to_numpy()


def make_prep():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ("num", "passthrough", NUM_COLS),
    ])


def rf_pipeline():
    return Pipeline([
        ("prep", make_prep()),
        ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                        random_state=42, n_jobs=-1)),
    ])


def lr_pipeline():
    return Pipeline([("prep", make_prep()), ("model", LinearRegression())])


@st.cache_resource(show_spinner="Training models...")
def train_models(data: pd.DataFrame):
    X, y = data[FEATURES], data[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "Random Forest": rf_pipeline(),
        "Linear Regression": lr_pipeline(),
        "Average per service (baseline)": CategoryMean(),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows, test_preds = [], {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        test_preds[name] = pred
        cv_mae = -cross_val_score(model, X, y, cv=cv,
                                  scoring="neg_mean_absolute_error").mean()
        rows.append({
            "Model": name,
            "MAE (test)": mean_absolute_error(y_te, pred),
            "RMSE (test)": float(np.sqrt(mean_squared_error(y_te, pred))),
            "R2 (test)": r2_score(y_te, pred),
            "MAE (5-fold CV)": cv_mae,
        })
    final = rf_pipeline().fit(X, y)  # final model uses all records
    return {
        "metrics": pd.DataFrame(rows).round(3),
        "final": final,
        "y_test": y_te.to_numpy(),
        "rf_test_pred": test_preds["Random Forest"],
    }


def aggregate_importance(pipe) -> pd.Series:
    names = pipe.named_steps["prep"].get_feature_names_out()
    imps = pipe.named_steps["model"].feature_importances_
    out = {}
    for n, v in zip(names, imps):
        if n.startswith("cat__"):
            base = next(c for c in CAT_COLS if n.startswith(f"cat__{c}_"))
        else:
            base = n.replace("num__", "")
        out[base] = out.get(base, 0) + v
    return pd.Series(out).sort_values(ascending=False)


def predict_with_range(pipe, rows: pd.DataFrame):
    """Mean prediction and 10th-90th percentile spread across the trees."""
    Xt = pipe.named_steps["prep"].transform(rows[FEATURES])
    trees = pipe.named_steps["model"].estimators_
    preds = np.array([t.predict(Xt) for t in trees])
    return preds.mean(axis=0), np.percentile(preds, 10, axis=0), \
        np.percentile(preds, 90, axis=0)


# ======================================================================
# Association rule mining (Apriori, pure Python)
# ======================================================================
def mine_rules(transactions, min_support=0.05, min_conf=0.5, max_len=3):
    cols = ["if (antecedent)", "then (consequent)", "support",
            "confidence", "lift", "_ante", "_cons"]
    tx = [frozenset(t) for t in transactions if len(t) > 0]
    n = len(tx)
    if n == 0:
        return pd.DataFrame(columns=cols)

    counts = {}
    for t in tx:
        for item in t:
            key = frozenset([item])
            counts[key] = counts.get(key, 0) + 1
    current = {k: v / n for k, v in counts.items() if v / n >= min_support}
    support = dict(current)

    size = 1
    while current and size < max_len:
        size += 1
        items = sorted({i for s in current for i in s})
        new = {}
        for combo in combinations(items, size):
            cand = frozenset(combo)
            if all(frozenset(sub) in current for sub in combinations(combo, size - 1)):
                sup = sum(1 for t in tx if cand <= t) / n
                if sup >= min_support:
                    new[cand] = sup
        support.update(new)
        current = new

    rows = []
    for itemset, sup in support.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for ante in combinations(sorted(itemset), r):
                a = frozenset(ante)
                c = itemset - a
                conf = sup / support[a]
                lift = conf / support[c]
                if conf >= min_conf and lift > 1:
                    rows.append({
                        "if (antecedent)": ", ".join(sorted(a)),
                        "then (consequent)": ", ".join(sorted(c)),
                        "support": round(sup, 3),
                        "confidence": round(conf, 3),
                        "lift": round(lift, 2),
                        "_ante": sorted(a), "_cons": sorted(c),
                    })
    if not rows:
        return pd.DataFrame(columns=cols)
    return (pd.DataFrame(rows)
            .sort_values(["lift", "confidence"], ascending=False)
            .reset_index(drop=True))


def show_rules(rules: pd.DataFrame) -> pd.DataFrame:
    return rules.drop(columns=["_ante", "_cons"])


# ======================================================================
# Workload assignment
# ======================================================================
def assign_jobs(queue, mech, pipe, load0, capacity):
    """Greedy: give each queued job to the mechanic who would finish it
    with the lowest total load (using that mechanic's experience level)."""
    load = dict(load0)
    rows = []
    for i, job in enumerate(queue, 1):
        options = []
        for _, m in mech.iterrows():
            j = {**job, "mechanic_experience": m["mechanic_experience"]}
            hrs = float(pipe.predict(pd.DataFrame([j])[FEATURES])[0])
            options.append((load[m["mechanic_code"]] + hrs, m["mechanic_code"], hrs))
        total, code, hrs = min(options)
        load[code] = total
        rows.append({
            "Job": i, "Vehicle": job["vehicle_type"],
            "Service": job["service_category"],
            "Complexity": job["complexity_level"],
            "Assigned mechanic": code,
            "Predicted hours": round(hrs, 2),
            "Mechanic load after (h)": round(total, 2),
            "Over capacity": total > capacity,
        })
    return pd.DataFrame(rows), load


# ===== UI =====
st.title("Repair Job Duration and Service Pattern Dashboard")
st.caption("Random Forest regression and association rule mining for mechanic "
           "workload planning (Local Automotive Repair Shops, Trento, Agusan del Sur)")

uploaded = st.sidebar.file_uploader("Upload repair job records (CSV)", type="csv")
raw, is_demo = load_data(uploaded)
data = prepare(raw)
if is_demo:
    st.warning("Showing SYNTHETIC DEMO DATA. Upload your real CSV in the sidebar. "
               "Demo output is not a research finding.")
if len(data) < 50:
    st.error("At least 50 completed jobs are needed to train the models.")
    st.stop()

# ---- Sidebar filters ----
st.sidebar.header("Filters")
dmin, dmax = data["date_received"].min().date(), data["date_received"].max().date()
date_range = st.sidebar.date_input("Date received", (dmin, dmax),
                                   min_value=dmin, max_value=dmax)
if len(date_range) != 2:
    st.info("Select both a start and an end date.")
    st.stop()
shops = st.sidebar.multiselect("Shop", sorted(data["shop"].unique()),
                               default=sorted(data["shop"].unique()))
vehicles = st.sidebar.multiselect("Vehicle type", sorted(data["vehicle_type"].unique()),
                                  default=sorted(data["vehicle_type"].unique()))
cats = st.sidebar.multiselect("Service category", sorted(data["service_category"].unique()),
                              default=sorted(data["service_category"].unique()))
mechs = st.sidebar.multiselect("Mechanic", sorted(data["mechanic_code"].unique()),
                               default=sorted(data["mechanic_code"].unique()))

st.sidebar.header("Association rule settings")
item_type = st.sidebar.radio("Rule items", ["Services", "Parts", "Services + parts"])
min_sup = st.sidebar.slider("Minimum support", 0.01, 0.30, 0.05, 0.01)
min_conf = st.sidebar.slider("Minimum confidence", 0.30, 1.00, 0.50, 0.05)

mask = (
    data["date_received"].between(pd.Timestamp(date_range[0]),
                                  pd.Timestamp(date_range[1]) + pd.Timedelta(days=1))
    & data["shop"].isin(shops)
    & data["vehicle_type"].isin(vehicles)
    & data["service_category"].isin(cats)
    & data["mechanic_code"].isin(mechs)
)
df = data[mask]
if df.empty:
    st.info("No records match the selected filters.")
    st.stop()

# ---- Models and rules (models use ALL records; filters affect the views) ----
bundle = train_models(data[FEATURES + [TARGET]])
metrics, pipe = bundle["metrics"], bundle["final"]
importance = aggregate_importance(pipe)

svc_tx = df["service_items"].tolist()
part_tx = df["part_items"].tolist()
both_tx = [a + b for a, b in zip(svc_tx, part_tx)]
rules_services = mine_rules(svc_tx, min_sup, min_conf)
rules_parts = mine_rules(part_tx, min_sup, min_conf)
rules_both = mine_rules(both_tx, min_sup, min_conf)
rules = {"Services": rules_services, "Parts": rules_parts,
         "Services + parts": rules_both}[item_type]

mech_info = (data.groupby("mechanic_code")["mechanic_experience"]
             .agg(lambda s: s.mode().iat[0]).reset_index())

tabs = st.tabs(["1. Data Exploration", "2. Data Mining", "3. Visualization",
                "4. Interpretation", "5. Decision Support", "6. Reporting"])

# ---------------------------------------------------------------- 1
with tabs[0]:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jobs", f"{len(df):,}")
    c2.metric("Avg duration (h)", f"{df[TARGET].mean():.2f}")
    c3.metric("Mechanics", df["mechanic_code"].nunique())
    c4.metric("Missing values", int(raw[REQUIRED_COLUMNS].isna().sum().sum()))
    st.dataframe(df[REQUIRED_COLUMNS].head(50))
    st.write("Summary statistics")
    st.dataframe(df[[TARGET, "queue_at_arrival", "n_services", "n_parts"]].describe().round(2))
    st.write("Missing values per column (uploaded data)")
    st.dataframe(raw[REQUIRED_COLUMNS].isna().sum().rename("missing"))
    st.plotly_chart(px.histogram(df, x=TARGET, nbins=30,
                                 title="Distribution of repair duration (hours)"))
    weekly = df.groupby("week").size().reset_index(name="jobs")
    st.plotly_chart(px.line(weekly, x="week", y="jobs", markers=True,
                            title="Jobs received per week"))

# ---------------------------------------------------------------- 2
with tabs[1]:
    st.subheader("A. Random Forest regression: repair duration")
    st.write("Models are trained on all records (80/20 split for testing, "
             "plus 5-fold cross-validation). The Random Forest is useful only "
             "if it beats both baselines.")
    st.dataframe(metrics, hide_index=True)
    plot_df = pd.DataFrame({"Actual (h)": bundle["y_test"],
                            "Predicted (h)": bundle["rf_test_pred"]})
    fig = px.scatter(plot_df, x="Actual (h)", y="Predicted (h)",
                     title="Random Forest: predicted vs actual (test set)")
    lo, hi = float(plot_df.min().min()), float(plot_df.max().max())
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi,
                  line=dict(dash="dash"))
    st.plotly_chart(fig)
    imp_df = importance.rename("importance").reset_index().rename(columns={"index": "factor"})
    st.plotly_chart(px.bar(imp_df, x="importance", y="factor", orientation="h",
                           title="Factors associated with repair duration"))

    st.subheader("B. Association rules")
    st.write(f"Items: **{item_type}**. Settings: support >= {min_sup}, "
             f"confidence >= {min_conf}, lift > 1 (change in the sidebar).")
    if rules.empty:
        st.info("No rules found. Try lowering minimum support or confidence, "
                "or check that jobs contain more than one service or part.")
    else:
        st.dataframe(show_rules(rules), hide_index=True)

# ---------------------------------------------------------------- 3
with tabs[2]:
    st.subheader("Interactive visualization")
    st.plotly_chart(px.box(df, x="service_category", y=TARGET, color="complexity_level",
                           title="Repair duration by service and complexity"))
    veh = df.groupby("vehicle_type", as_index=False)[TARGET].mean()
    st.plotly_chart(px.bar(veh, x="vehicle_type", y=TARGET,
                           title="Average duration by vehicle type (hours)"))
    cap_week = st.slider("Weekly capacity per mechanic (hours)", 20, 60, 40)
    wk = df.groupby(["week", "mechanic_code"])[TARGET].sum().reset_index()
    avg_wk = wk.groupby("mechanic_code", as_index=False)[TARGET].mean()
    fig = px.bar(avg_wk, x="mechanic_code", y=TARGET,
                 title="Average hours of work per week by mechanic")
    fig.add_hline(y=cap_week, line_dash="dash", annotation_text="capacity")
    st.plotly_chart(fig)
    dow_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow = df.groupby("day_of_week").size().reindex(dow_order).fillna(0).reset_index(name="jobs")
    st.plotly_chart(px.bar(dow, x="day_of_week", y="jobs", title="Jobs by day of week"))
    pick = st.selectbox("Drill down: mechanic", sorted(df["mechanic_code"].unique()))
    st.dataframe(df[df["mechanic_code"] == pick][REQUIRED_COLUMNS])

# ---------------------------------------------------------------- 4
with tabs[3]:
    st.subheader("Interpretation and insights")
    top = importance.head(3)
    st.markdown("**Factors most associated with repair duration:** "
                + ", ".join(f"{n.replace('_', ' ')} ({v:.0%})" for n, v in top.items())
                + ". Importance shows association in the model, not proof of cause.")
    cx = df.groupby("complexity_level")[TARGET].mean().round(2)
    st.markdown("**Average duration by complexity:** "
                + "; ".join(f"{k}: {v} h" for k, v in cx.items()))
    rf_row = metrics[metrics["Model"] == "Random Forest"].iloc[0]
    st.markdown(f"**Model accuracy:** on the test set, predictions are off by "
                f"about {rf_row['MAE (test)']:.2f} hours on average (MAE), "
                f"with R2 = {rf_row['R2 (test)']:.2f}.")
    st.markdown("**Service patterns:**")
    if rules_services.empty:
        st.write("No service rules at the current settings.")
    else:
        for _, r in rules_services.head(5).iterrows():
            st.write(f"- When a job includes {r['if (antecedent)']}, it also includes "
                     f"{r['then (consequent)']} in {r['confidence']:.0%} of cases "
                     f"(lift {r['lift']}).")
    st.caption("Validate these patterns with shop owners and mechanics before "
               "treating them as findings.")

# ---------------------------------------------------------------- 5
with tabs[4]:
    st.subheader("A. Job duration estimator")
    c1, c2, c3 = st.columns(3)
    v = c1.selectbox("Vehicle type", sorted(data["vehicle_type"].unique()), key="est_v")
    cat = c1.selectbox("Main service category", sorted(data["service_category"].unique()),
                       key="est_cat")
    cx_sel = c2.selectbox("Complexity", sorted(data["complexity_level"].unique()),
                          key="est_cx")
    exp = c2.selectbox("Mechanic experience", sorted(data["mechanic_experience"].unique()),
                       key="est_exp")
    q = c3.slider("Jobs in progress on arrival", 0, max(10, int(data["queue_at_arrival"].max())), 2,
                  key="est_q")
    nparts = c3.number_input("Number of parts", 0, 20, 1, key="est_np")
    age_sel = c1.selectbox("Vehicle age band", sorted(data["vehicle_age_band"].unique()),
                           key="est_age")
    all_services = sorted({s for items in data["service_items"] for s in items})
    sel_services = st.multiselect("All services in this job", all_services)

    job = {
        "vehicle_type": v, "vehicle_age_band": age_sel,
        "service_category": cat, "complexity_level": cx_sel,
        "mechanic_experience": exp,
        "day_of_week": pd.Timestamp.today().day_name()[:3],
        "n_services": max(1, len(sel_services)), "n_parts": int(nparts),
        "queue_at_arrival": q,
    }
    mean_p, p10, p90 = predict_with_range(pipe, pd.DataFrame([job]))
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted duration", f"{mean_p[0]:.1f} h")
    m2.metric("Typical range (10th to 90th pct)", f"{p10[0]:.1f} to {p90[0]:.1f} h")
    m3.metric("Suggested appointment slot", f"{math.ceil(p90[0] * 2) / 2:.1f} h")
    st.caption("The suggested slot covers about 90% of the model's tree predictions "
               "for similar jobs, rounded up to the next half hour.")

    sel = set(sel_services)
    tips = []
    for _, r in rules_services.iterrows():
        if set(r["_ante"]) <= sel and not set(r["_cons"]) <= sel:
            tips.append(f"Customers who get {r['if (antecedent)']} also get "
                        f"{r['then (consequent)']} in {r['confidence']:.0%} of jobs: "
                        f"consider offering it as a bundle.")
    for t in tips[:3]:
        st.info(t)

    if "queue" not in st.session_state:
        st.session_state.queue = []
    if st.button("Add this job to the queue"):
        st.session_state.queue.append(job)

    st.subheader("B. Mechanic workload and job assignment")
    cap_day = st.slider("Daily capacity per mechanic (hours)", 4, 12, 8)
    st.write("Hours already assigned today")
    cols = st.columns(len(mech_info))
    load0 = {}
    for col, (_, r) in zip(cols, mech_info.iterrows()):
        load0[r["mechanic_code"]] = col.number_input(
            f"{r['mechanic_code']} ({r['mechanic_experience']})", 0.0, 24.0, 0.0, 0.5)

    queue = st.session_state.queue
    plan = pd.DataFrame()
    if not queue:
        st.info("Add jobs to the queue above to get suggested assignments.")
    else:
        plan, final_load = assign_jobs(queue, mech_info, pipe, load0, cap_day)
        st.dataframe(plan, hide_index=True)
        load_df = pd.DataFrame({"mechanic": list(final_load),
                                "hours": list(final_load.values())})
        fig = px.bar(load_df, x="mechanic", y="hours",
                     title="Planned load per mechanic (hours)")
        fig.add_hline(y=cap_day, line_dash="dash", annotation_text="capacity")
        st.plotly_chart(fig)
        if st.button("Clear queue"):
            st.session_state.queue = []
            st.rerun()

    st.subheader("C. Parts and service bundles")
    if rules_parts.empty:
        st.write("No part rules at the current settings.")
    else:
        for _, r in rules_parts.head(5).iterrows():
            st.write(f"- Keep **{r['if (antecedent)']}** and **{r['then (consequent)']}** "
                     f"in stock together (confidence {r['confidence']:.0%}, "
                     f"lift {r['lift']}).")
    st.caption("Recommendations are rule-based and should be reviewed by the shop.")

# ---------------------------------------------------------------- 6
with tabs[5]:
    st.subheader("Downloadable reports")
    weekly_h = (df.groupby("mechanic_code")[TARGET]
                .agg(jobs="count", total_hours="sum", avg_hours="mean")
                .round(2).reset_index())
    st.dataframe(weekly_h, hide_index=True)
    st.download_button("Download mechanic workload summary (CSV)",
                       weekly_h.to_csv(index=False).encode("utf-8"),
                       "mechanic_workload_summary.csv", "text/csv")
    if not rules.empty:
        st.download_button("Download association rules (CSV)",
                           show_rules(rules).to_csv(index=False).encode("utf-8"),
                           "association_rules.csv", "text/csv")
    rf = metrics[metrics["Model"] == "Random Forest"].iloc[0]
    report = [
        "# Repair Workload Analysis Summary",
        f"Data source: {'SYNTHETIC DEMO DATA' if is_demo else 'uploaded CSV'}",
        f"Jobs analyzed (after filters): {len(df):,}",
        f"Average repair duration: {df[TARGET].mean():.2f} hours",
        "", "## Random Forest model (test set)",
        f"MAE: {rf['MAE (test)']:.2f} h, RMSE: {rf['RMSE (test)']:.2f} h, "
        f"R2: {rf['R2 (test)']:.2f}",
        "", "## Top factors",
    ] + [f"- {n.replace('_', ' ')}: {v:.0%}" for n, v in importance.head(5).items()] + [
        "", "## Top service rules",
    ] + ([f"- {r['if (antecedent)']} -> {r['then (consequent)']} "
          f"(confidence {r['confidence']:.0%}, lift {r['lift']})"
          for _, r in rules_services.head(5).iterrows()] or ["- none at current settings"])
    st.download_button("Download summary report (Markdown)",
                       "\n".join(report).encode("utf-8"),
                       "repair_summary.md", "text/markdown")
