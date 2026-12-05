# Fraud detection: deployment, scoring, monitoring

One folder, six working files. The model is trained and deployed by your notebook. One scoring service scores
transactions, one monitoring job checks the model, and one Streamlit app serves the fraud team and the model owner.
Everything that is stored (models, scores, decisions, checks) lives in PostgreSQL, schema `fraud_detection`.

| File | What it does |
|---|---|
| `End_to_End_Fraud_Detection_ML_PostgreSQL.ipynb` | your notebook, unchanged: trains, evaluates and saves the model to PostgreSQL. Saving = deploying |
| `database.sql` | adds 7 tables next to the notebook's 4, and a trigger that copies every saved model into `deployments` |
| `scoring.py` | the one scoring service: scheduled job, batch and single transactions all use it |
| `monitoring.py` | builds the training reference once, runs every check each day, sends Teams alerts |
| `app.py` | the Streamlit app: 5 fraud pages, 7 monitoring pages, 1 admin page |
| `synthetic_data.py` | test only: `--reset` replays 1 Nov – 3 Dec 2026 with planted problems; `--live` adds each new hour of normal transactions (used by the hourly job). Remove the feed step when real data comes |
| `.streamlit/config.toml` | theme only (G4 teal), no logic |

## Where it runs: everything online

| Part | Runs on | Does |
|---|---|---|
| **Database** | Neon (free hosted PostgreSQL) | all tables: models, transactions, scores, labels, checks |
| **Dashboard** | Streamlit Community Cloud (`app.py`) | all pages, behind `APP_PASSWORD`: fraud alerts, single and batch prediction, monitoring, deployments |
| **Hourly job** | GitHub Actions `.github/workflows/hourly.yml` | `synthetic_data.py --live` adds the last hour's transactions, then `scoring.py` scores them and sends fraud alerts |
| **Daily job** | GitHub Actions `.github/workflows/daily.yml` | `monitoring.py` checks yesterday and sends the monitoring alerts and the daily report (04:00 UTC = 07:00 in Addis Ababa) |

The app detects where it runs. With a database (`DATABASE_URL`, or the local `PG*` values) it shows all pages. Without
one it loads the model from `models/` and shows prediction and explanation pages only. Locally, put the same
`DATABASE_URL` in `.env` and `streamlit run app.py` shows the same data as the online app.

### Move the local database to Neon (once)
1. neon.com → sign up → **New project** (Postgres 17, region **AWS US East**, close to Streamlit Cloud and GitHub).
   **Connect** → copy the connection string (`postgresql://...neon.tech/neondb?sslmode=require...`).
2. Dump the local schema and load it into Neon (PowerShell; use your PostgreSQL version folder):
   ```
   $PG = "C:\Program Files\PostgreSQL\17\bin"
   & "$PG\pg_dump.exe" -h localhost -U postgres -d Tibora_AI -n fraud_detection --no-owner --no-privileges -f fraud.sql
   & "$PG\psql.exe" "NEON_CONNECTION_STRING" -v ON_ERROR_STOP=1 -f fraud.sql
   ```
3. In `.env`, add `DATABASE_URL=NEON_CONNECTION_STRING`. From now on every script and the local app use Neon.

### Secrets
| Where | Keys |
|---|---|
| GitHub repo → Settings → Secrets and variables → Actions | `DATABASE_URL`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` |
| Streamlit app → Settings → Secrets | `DATABASE_URL`, `APP_PASSWORD`, `GEMINI_API_KEY`, optional `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` |

### Free limits
Neon free: 1 GB storage (this project starts around 140 MB and grows a few MB a day) and 100 compute-hours a month;
the database sleeps after 5 idle minutes and wakes in about a second. GitHub Actions on a private repo: 2,000
minutes a month; the hourly job takes about 1 minute once the packages are cached.

### Deploy a model
1. Train in the notebook; it saves the model to PostgreSQL (the trigger records a new version).
2. `python monitoring.py reference bank_transaction.csv` (new drift baseline).
3. `python monitoring.py export` writes `models/fraud_model.joblib.gz` (the exact file stored in the database, same hash),
   `models/model_card.json` (version, metrics, thresholds, rules, features) and `models/training_reference.csv`
   (5,000 training rows + up to 20,000 test rows, model features only).
4. Push to GitHub. The first time:
   ```
   git init
   git add .
   git commit -m "deploy v1"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/fraud-detection.git
   git push -u origin main
   ```
   Later deployments: `git add models` → `git commit -m "deploy v2"` → `git push`.
   `.gitignore` keeps `.env`, the notebook, `bank_transaction.csv`, `database.sql` and `fraud.sql` off GitHub.
5. First time only: share.streamlit.io → **Create app** → your repo, branch `main`, file `app.py`, Python 3.13 →
   Advanced settings → Secrets: `GEMINI_API_KEY = "..."` (optional) → **Deploy**. After that, every push redeploys.

### Monitor it
GitHub Actions runs `scoring.py` every hour and `monitoring.py` every morning against Neon (see above). They always use the
active version. To run one now: GitHub → **Actions** → choose the workflow → **Run workflow**.

## Tables (schema `fraud_detection`)

| Table | Written by | Holds |
|---|---|---|
| `model`, `model_features` | notebook | the active model and its features (the notebook keeps only one) |
| `incoming_transactions`, `predictions` | notebook | the notebook's 500-row demo; not used by this system |
| `deployments` | trigger | every model ever saved: hash, model file, metrics, quality gate, mode, active flag |
| `transactions` | your feed | the live transactions to score (append only) |
| `scores` | `scoring.py`, app | every prediction ever made, never overwritten: source = job / batch / single |
| `fraud_cases` | app, investigations | decisions: fraud / legit / review. These are the labels for performance |
| `training_reference` | `monitoring.py reference` | model features of the training rows and the test-set scores (drift baseline) |
| `job_runs` | `scoring.py` | every scoring run: rows, failures, message |
| `check_results` | `monitoring.py` | one row per check per day: value, status, owner, detail, acknowledgement |

Why new tables instead of the notebook's: `incoming_transactions` is replaced by notebook cell 46 every time the
notebook runs, and `predictions` is deleted (cascade) whenever a new model is saved. Live data must survive a retrain.

## Setup (once)

1. `pip install -r requirements.txt`. Use the same scikit-learn version as training: the Deployments page
   shows the versions saved with the model.
2. Copy `.env.example` to `.env` and fill in the PostgreSQL password (and the Teams webhook link, if you want alerts).
3. Run the notebook. It trains and saves the model.
4. `psql -h localhost -U postgres -d Tibora_AI -f database.sql` to create the tables and the trigger, and to record
   the current model as version 1.
5. `python monitoring.py reference bank_transaction.csv` to build the drift baseline (same seed-42 split as the
   notebook, model features only).

## Daily operation

| What | Command | When |
|---|---|---|
| score new transactions | `python scoring.py` | every hour (cron or Windows Task Scheduler) |
| run the checks and send alerts | `python monitoring.py` | every morning; it checks yesterday (a complete day) |
| retrain and deploy | run the notebook up to cell 45 | when needed; the trigger records the new version |
| dashboard | `streamlit run app.py` | always on |

Example cron: `0 * * * * cd /path && python scoring.py` and `30 7 * * * cd /path && python monitoring.py`.

When you re-run the notebook against the live database, skip cell 42 (drops the old `fraud_ml` schema) and cells
46–56 (the demo batch).

## Streamlit Community Cloud
- Main file `app.py`, Python 3.13. Secrets (top level, Streamlit exposes them as environment variables):
  ```
  DATABASE_URL = "postgresql://...neon.tech/neondb?sslmode=require"
  APP_PASSWORD = "choose-a-strong-password"
  GEMINI_API_KEY = "..."
  ```
- Streamlit Cloud only runs the app; the jobs run on GitHub Actions against the same database.

## Pages

The sidebar follows the G4 monitoring layout: dark teal, grouped pages, then FILTERS (period: Today, Yesterday,
7 days, Since launch, Custom) and DATA STATUS at the bottom. Every page starts with the same header: model version
and mode, data freshness, FAIL / WARN count (links to Monitoring alerts), active dates, and an ⓘ help popover.
Colours, the Kifiya teal and orange, come from `.streamlit/config.toml` and one Plotly template.

| Group | Page | Question | What's on it |
|---|---|---|---|
| Fraud detection | Overview | Is everything fine today? | KPIs with change vs the previous period, health per area with links, flagged per day, open alerts |
| | Fraud alerts | Which transactions to review first? | queue sorted by expected loss; open a case: gauge, SHAP waterfall, LIME, position vs training; record a decision |
| | Single prediction | Is this transaction fraud, and why? | score a new transaction (what-if delta) or find one by id; gauge, SHAP waterfall, LIME with SHAP agreement, rare-value flags |
| | Batch prediction | What does the model say for these dates or this file? | results and download; **SHAP summary** (global importance, beeswarm, dependence); explain any one transaction |
| | Fraud trends | Where and when does fraud show up? | amount flagged, confirmed fraud rate, breakdown by merchant / state / device, weekday × hour heatmap |
| Monitor | Scoring service | Does scoring run, with the right model? | tabs: Model artifacts · Scoring pipeline · Score list · Score dashboard (as in G4) |
| | Data quality | Are the inputs complete? | status grid, missing heatmap, unseen values, feature validation table |
| | Feature drift | Do inputs and scores still look like training? | tabs: Features (CSI bars per day, heatmap, top-5 timeline) · Fraud score (PSI per day, live vs test distribution, PSI by bin) · One feature (distribution, quantiles, definition-difference flag) |
| | Output & rules | Is the model flagging as expected? | flag rate vs expected band, score distribution, rule hit rates, rules vs model, fairness |
| Model | Model performance | Does it catch fraud? | on confirmed outcomes: PR-AUC lift vs gate, PR curve, calibration, confusion matrix, lift by decile, rules, recall by group |
| | Explainability (XAI) | What drives the scores? | tabs: Global drivers (live vs training + SHAP summary) · Driver stability · Reasons per day · Feature effects |
| Operate | Monitoring alerts | What is wrong now, who acts? | open WARN / FAIL, acknowledge / snooze / resolve, history, Teams summary |
| Admin | Deployments | Which model is live? | every version, mode switch, rollback |

Fraud alerts are transactions to review. Monitoring alerts are problems with data, the job or the model.

Local explanations: SHAP (exact contributions, adds up to the score) and LIME (a local linear fit, same setup as the
notebook: decile discretizer, 3,000 samples). The app shows how many of their top 5 drivers agree and the LIME R².

## Alerts on Telegram (and Teams)

Three messages are sent automatically:

| Message | Sent by | When |
|---|---|---|
| 🚨 **Fraud alert** | `scoring.py` (hourly) | only if the run has a fraud spike (≥ 1.5× the usual rate for that hour and ≥ 10 frauds), a fraud flag with the High Amount rule, or the job failed. It contains the signals and the top 5 cases by expected loss. |
| 🔴 **Monitoring alert** | `monitoring.py` (daily) | when a check newly turns WARN or FAIL, or a FAIL clears. Each issue comes with its owner and next action. Snoozed checks are skipped, and each issue is sent once. |
| 🛡️ **Daily report** | `monitoring.py` (daily) | every day, for yesterday: overall status, volume vs 7-day average, fraud and warning rates vs usual, amount flagged and expected loss, why transactions were flagged (rule shares), top 5 cases, model health (PASS/WARN/FAIL with details), resolved issues, performance on labelled data, and next actions. |

On the Monitoring alerts page you can send each one by hand: **Send test message**, **Send daily report**, **Send last-hour fraud alert**.
The thresholds are `SPIKE_RATIO`, `SPIKE_MIN_FRAUDS` and `CRITICAL_RULE` at the top of the alert section in `monitoring.py`.

Set up Telegram once:

1. In Telegram, open **@BotFather**, send `/newbot`, choose a name. It replies with a **bot token**.
2. Open your new bot and press **Start** (or add the bot to a group for team alerts and send one message there).
3. In a browser open `https://api.telegram.org/bot<TOKEN>/getUpdates` and copy the number after `"chat":{"id":`
   (group ids start with `-`).
4. Put both in `.env`: `TELEGRAM_BOT_TOKEN=...` and `TELEGRAM_CHAT_ID=...`, then restart the app.
5. Monitoring alerts page → **Send test message**.

Never put the token in code, chats or GitHub. Teams works the same way with `TEAMS_WEBHOOK_URL`; both can be on.

## AI analyst (Gemini)

Every page has an **✨ AI analyst** panel under the header:
- **Summarize this page**: headline, what stands out (with figures), risks and the next step with its owner.
- **Ask a question**: type it, or click one of the suggested questions for that page. Follow-up questions keep the context.
- **Explain with AI** under each local (LIME/SHAP) and global SHAP explanation.

How it stays reliable:
- **Grounded**: the AI receives only the figures on the current page, the period totals and open checks, and a short
  knowledge base (model version and mode, thresholds, quality gate, check rules, owners, drift bands, label delay).
  It is told to say when the data does not answer the question, and to decline anything unrelated to this dashboard.
- **Checked**: every figure in an answer is compared with the data sent to it. You see "✓ Verified: all N figures match"
  or "⚠ 2 of 5 figures were not found in the dashboard data" with the figures listed.
- **Safe failure**: quota limits, a wrong key or an unavailable model show a short message; the dashboard keeps working.
- **Cheap**: answers are cached for an hour, so the same question on the same data costs nothing.

Setup: `GEMINI_API_KEY=...` in `.env` (and in the Streamlit secrets online). Optional `GEMINI_MODEL`; without it the app
tries `gemini-flash-latest`, then `gemini-2.5-flash`. Without a key the panel shows how to turn it on.

## Explanations
- **Global · SHAP** (Batch prediction, Explainability): what drives the model overall: importance, beeswarm, dependence.
- **Local · LIME** (Single prediction, Fraud alerts, Batch, Explainability → choose Fraud / Warning / No and a prediction):
  why this one transaction got its score. Switch to **SHAP · contributions** for exact numbers that add up to the score,
  or **Compared with training** to see unusual values. Under each one, **Explain with AI** turns it into plain language.

## Checks (status PASS / WARN / FAIL / INFO)

| Area | Check | Rule |
|---|---|---|
| Model integrity | Model in database = active version | else FAIL |
| | Rescored = saved scores (200 a day) | 100% PASS, ≥ 99% WARN, else FAIL |
| | Production only after quality gate | FAIL if production while the gate failed |
| | One model version per day | WARN if more |
| Scoring job | Job runs | FAIL if a gap > 3 h; WARN if a run failed or was partial |
| | Coverage | 100% PASS, ≥ 99% WARN, else FAIL (last hour excluded) |
| | Duplicate transaction ids | 0, else FAIL |
| | Volume vs 7-day average | 0.5×–2× PASS, else WARN (complete days only) |
| | Scoring delay, data freshness | INFO; freshness FAIL if no data for 3 h today |
| Data quality | Unreadable dates or times | 0, else FAIL |
| | Missing values / unseen categories (worst feature) | ≤ 1% PASS, else WARN |
| | Outside training range | INFO |
| Drift | Feature CSI, weighted drift, score PSI vs test set and vs day before | < 0.10 PASS, < 0.25 WARN, else FAIL; ≥ 200 rows |
| Output | Fraud flag rate | 2–8% PASS, > 15% FAIL, else WARN |
| | High Amount rule rate | ≤ 2% PASS, else WARN (its threshold is the training 99th percentile) |
| Fairness | Flag rate by gender and age band | INFO |
| Performance | PR-AUC lift on the week that matured 14 days ago | ≥ 1.2 PASS (the notebook's gate), else WARN; ≥ 30 frauds |
| Explainability | Drivers vs training (Spearman of mean abs SHAP) | ≥ 0.8 PASS, else WARN |

Calendar features (`Transaction_Day`, `Transaction_DayOfWeek`) are left out of daily drift: a single day has only
one value for them. Scores are compared with the test-set scores, not the training scores (the model memorises its
training rows).

## Things found in the notebook
- With your data the model has almost no skill (test ROC-AUC 0.503, PR-AUC lift 1.02 against the 1.2 gate), so it
  runs in shadow mode and the app says so on every page.
- `Gender` and `Age` are model features although the notebook text says protected attributes are excluded. The app
  reports flag rate and recall by gender and age band. Removing them is your decision.
- A zero `Account_Balance` makes `Amount_to_Balance` missing, and the RandomForest refuses missing values, so the
  notebook's inference would stop on the whole batch. `scoring.py` scores the other rows and records
  "missing value: Amount_to_Balance" for those, and the monitoring flags them.

## Synthetic test (answer key)
`python synthetic_data.py --reset` (test database only: it empties the live tables) resamples `bank_transaction.csv`
into about 180,000 transactions from Sun 1 Nov 12:00 to Thu 3 Dec 2026. It runs `scoring.py` every hour and
`monitoring.py` every night. Fraud is confirmed 14 days after the transaction.

| Date (2026) | Planted problem | What the monitoring showed (verified) |
|---|---|---|
| Sun 1 Nov 12:00 | deployment, half a day of traffic | version 1 on Deployments; drift and score PSI FAIL, flag rate WARN (afternoon-only traffic, expected) |
| Mon 2 Nov | first full day | Score PSI vs day before WARN (compared with the half day) |
| Fri 6 Nov | 2% of accounts with balance 0 | Missing values WARN, Coverage FAIL (those rows can't be scored), Job runs WARN (partial runs) |
| Mon 9 – Sun 15 Nov | fraud attack: Electronics at night, fraud 7–8% | Fraud trends: confirmed fraud rate up. Performance from 23 Nov: lift on the labelled week 1.8 → 3.0, recall 12% → 22% |
| Tue 10 Nov 02:00–08:00 | scoring job did not run | Job runs FAIL (6 h gap); scoring delay spike when it caught up |
| Fri 13 Nov | new merchant category "QR Payment" | Unseen categories WARN, Merchant_Category drift WARN |
| Mon 16 Nov 09:00 | model retrained (version 2) and switched to production with a failed gate | Production only after quality gate FAIL (16–18 Nov), One model version per day WARN |
| Wed 18 Nov 09:00 | rollback to version 1 | One model version per day WARN; the FAIL clears on 19 Nov |
| Fri 20 Nov → 3 Dec | amounts rise 2% a day | High Amount rule rate WARN from 20 Nov (3% → 25%); Transaction_Amount CSI WARN from 26 Nov, FAIL from 2 Dec |
| Thu 26 Nov | 0.5% duplicate transaction ids | Duplicate transaction ids FAIL |
| Sun 29 Nov | volume at 40% | Volume vs 7-day average WARN |
| Tue 1 Dec | time format changes to HH:MM | Unreadable dates or times FAIL, Coverage FAIL, Job runs WARN (failed runs) |

Days with no planted problem (3–5, 7–9, 11–12, 14–15 and 19 Nov) are all PASS or INFO.

Verified on stand-in data with the same 24 columns as `bank_transaction.csv` (40,000 rows with a mild
night / overdraft / Electronics signal), so that model passed its gate. With your real file the numbers will differ
and the model will run in shadow mode.
