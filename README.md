# Repair Job Duration Prediction and Service Pattern Mining

Interactive decision support dashboard for mechanic workload planning in local automotive repair shops of Trento, Agusan del Sur. Capstone Project 1 starter (BSIS).

> **Important:** With no uploaded file, the app runs on **synthetic demo data** so you can preview the layout. Demo output is not a research finding. Replace it with real, permitted shop records before presenting any results.

## What it does

| Tab | Module | Contents |
|---|---|---|
| 1 | Data Exploration | Job counts, summary statistics, missing values, duration distribution, jobs per week |
| 2 | Data Mining | Random Forest regression vs. two baselines (MAE, RMSE, R2, 5-fold CV), predicted vs. actual plot, feature importance, association rules (support, confidence, lift) |
| 3 | Interactive Visualization | Sidebar filters (shop, date, vehicle type, service, mechanic), duration by service/complexity/vehicle, mechanic weekly hours vs. capacity, drill-down |
| 4 | Interpretation | Plain-language explanation of factors, model accuracy, and service patterns |
| 5 | Decision Support | Job duration estimator with suggested appointment slot, bundle suggestions, job queue with suggested mechanic assignment, parts stocking suggestions |
| 6 | Reporting | Download workload summary (CSV), association rules (CSV), and a summary report (Markdown) |

**Methods**
- **Random Forest Regression (primary):** predicts `repair_duration_hours` from vehicle type, vehicle age band, service category, complexity, mechanic experience, day of week, number of services, number of parts, and queue length. Compared with Linear Regression and an "average duration per service" baseline. Evaluated with an 80/20 test split and 5-fold cross-validation. The final model is trained on all records.
- **Association Rule Mining (complementary):** a pure-Python Apriori (itemsets up to size 3) over each job's services and/or parts, reporting support, confidence, and lift. Only rules with lift > 1 are shown. If your proposal names `mlxtend`, either update the proposal to say Apriori is implemented directly, or replace `mine_rules()` with mlxtend's `apriori` and `association_rules`.

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Using your own data

Upload a CSV in the sidebar with one row per completed job and these columns:

| Column | Description |
|---|---|
| `job_id` | Unique job order number |
| `date_received` | Date the vehicle was received (YYYY-MM-DD) |
| `vehicle_type` | e.g., Motorcycle, Sedan, SUV, Pickup, Truck |
| `service_category` | Main service (e.g., Oil Change, Brake Repair) |
| `services_list` | All services in the job, separated by `;` |
| `parts_used` | Parts used, separated by `;` (can be empty) |
| `complexity_level` | Shop-defined level, e.g., Simple, Moderate, Complex |
| `mechanic_code` | Coded mechanic ID (e.g., M1). Do not use real names |
| `mechanic_experience` | e.g., Junior or Experienced (the name `mechanic_experience_level` from the proposal also works) |
| `queue_at_arrival` | Number of jobs in progress when the vehicle arrived |
| `repair_duration_hours` | Finish time minus start time, in hours (target) |

Example:

```csv
job_id,date_received,vehicle_type,service_category,services_list,parts_used,complexity_level,mechanic_code,mechanic_experience,queue_at_arrival,repair_duration_hours
J-0001,2026-03-02,Sedan,Oil Change,Oil Change; Oil Filter Replacement,Engine Oil; Oil Filter,Simple,M1,Experienced,2,0.9
J-0002,2026-03-02,Pickup,Brake Pad Replacement,Brake Pad Replacement,Brake Pads,Moderate,M3,Junior,3,2.4
```

**Optional columns** (used if present, ignored if not):

| Column | How it is used |
|---|---|
| `shop` | Adds a Shop filter in the sidebar |
| `vehicle_age_band` | e.g., `0-5 yrs`, `6-10 yrs`, `11+ yrs`; used as a model predictor and in the estimator |
| `job_status` | Jobs marked `Cancelled` are removed automatically |
| `vehicle_make_model`, `start_time`, `finish_time` | Kept in the data but not used by the models |

At least 50 completed jobs are needed to train the models; a few hundred is much better.

## Ethics and privacy

- Do not collect customer names, contact numbers, or plate numbers (Data Privacy Act of 2012, RA 10173).
- Identify mechanics by code only. Use workload results for planning, not for ranking or punishing individual mechanics, and tell participants this.
- Get written permission from each shop owner.

## Things to customize with your adviser

- Which features go into the model (`CAT_COLS`, `NUM_COLS`, `FEATURES` in `app.py`).
- Random Forest settings in `rf_pipeline()`.
- Apriori limits (`max_len`) and the support and confidence defaults.
- The assignment rule in `assign_jobs()` and the capacity values.

## Limitations

- Predictions for rare job types or combinations are unreliable (for example, a service with only a few records). The model also learns the effect of mechanic experience from data; with little data, it can look inconsistent.
- On the synthetic demo data, Linear Regression may beat Random Forest because the demo durations are generated by a simple formula. Do not draw conclusions from demo results; compare the models on your real data.
- Association rules need jobs with more than one service or part. Support and confidence thresholds should be tuned to your dataset size.
- The suggested slot comes from the spread of the forest's tree predictions. It is a practical guide, not a guarantee.
- Assignment is a simple greedy rule, not an optimal schedule.

## Deploy to GitHub and Streamlit Community Cloud

1. Create a GitHub repository (public for the free Streamlit plan) and upload `app.py`, `requirements.txt`, `README.md`, and `.gitignore` to the repository root:

```bash
git init
git add .
git commit -m "Initial commit: repair workload dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/repair-dashboard.git
git push -u origin main
```

2. Go to share.streamlit.io, sign in with GitHub, click "Create app", and pick the repository, the `main` branch, and `app.py`.
3. Under "Advanced settings", choose Python 3.11 or 3.12, then click "Deploy".

Do not commit real shop records. Upload them through the app's sidebar instead, or use anonymized data only. A public repository is visible to everyone.

## Project structure

```
repair-dashboard/
  app.py             # Streamlit dashboard
  requirements.txt   # Python dependencies
  README.md
  .gitignore
```

## Tech stack

Python, Pandas, NumPy, Scikit-learn, Streamlit, Plotly (PostgreSQL/MySQL can be added later for storing job records).
