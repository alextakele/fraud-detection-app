import gzip
import hashlib
import io
import sys
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

import monitoring
from scoring import (FEED_COLUMNS, ID_COL, LABEL_DELAY_DAYS, activate_version, deploy, deployment, execute, get_engine,
                     load_model, prepare_features, read_sql, run_job, set_mode)

TRAINING_FILE = "bank_transaction.csv"
START = pd.Timestamp("2026-11-01 12:00", tz="UTC")
END = pd.Timestamp("2026-12-04 00:00", tz="UTC")
RETRAIN_AT = pd.Timestamp("2026-11-16 09:00", tz="UTC")
ROLLBACK_AT = pd.Timestamp("2026-11-18 09:00", tz="UTC")
JOB_DOWN = (pd.Timestamp("2026-11-10 02:00", tz="UTC"), pd.Timestamp("2026-11-10 08:00", tz="UTC"))
LIVE_POOL = (pd.Timestamp("2026-11-02", tz="UTC"), pd.Timestamp("2026-11-06", tz="UTC"))
MAX_CATCH_UP_HOURS = 72
rng = np.random.default_rng(2026)


def day_volume(day):
    volume = 4500 if day.day_of_week >= 5 else 6000
    return int(volume * (0.4 if day == pd.Timestamp("2026-11-29", tz="UTC") else 1))


def make_transactions(training):
    frames = []
    for day in pd.date_range(START.normalize(), END - pd.Timedelta(days=1), freq="D"):
        first = max(day, START)
        n = int(day_volume(day) * (day + pd.Timedelta(days=1) - first) / pd.Timedelta(days=1))
        rows = training.sample(n, replace=True, random_state=int(rng.integers(10**9))).reset_index(drop=True)
        rows["received_at"] = first + pd.to_timedelta(rng.uniform(0, (day + pd.Timedelta(days=1) - first).total_seconds(), n), unit="s")
        if pd.Timestamp("2026-11-09", tz="UTC") <= day <= pd.Timestamp("2026-11-15", tz="UTC"):
            attack = training.sample(int(n * 0.03), random_state=int(rng.integers(10**9))).reset_index(drop=True)
            attack = attack.assign(Merchant_Category="Electronics", Is_Fraud=1,
                                   received_at=day + pd.to_timedelta(rng.uniform(0, 5 * 3600, len(attack)), unit="s"))
            rows = pd.concat([rows, attack], ignore_index=True)
        if day == pd.Timestamp("2026-11-06", tz="UTC"):
            rows.loc[rows.sample(frac=0.02, random_state=6).index, "Account_Balance"] = 0
        if day == pd.Timestamp("2026-11-13", tz="UTC"):
            rows.loc[rows.sample(frac=0.03, random_state=13).index, "Merchant_Category"] = "QR Payment"
        if day >= pd.Timestamp("2026-11-20", tz="UTC"):
            rows["Transaction_Amount"] = (rows["Transaction_Amount"] * 1.02 ** (day - pd.Timestamp("2026-11-19", tz="UTC")).days).round(2)
        rows[ID_COL] = [str(uuid.UUID(int=int(x))) for x in rng.integers(0, 2**62, len(rows))]
        if day == pd.Timestamp("2026-11-26", tz="UTC"):
            copies = rows.sample(frac=0.005, random_state=26).assign(received_at=lambda d: d["received_at"] + pd.Timedelta(minutes=5))
            rows = pd.concat([rows, copies], ignore_index=True)
        at = rows["received_at"]
        rows["Transaction_Date"] = at.dt.strftime("%d-%m-%Y")
        rows["Transaction_Time"] = (at.dt.strftime("%H:%M") if day == pd.Timestamp("2026-12-01", tz="UTC")
                                    else at.dt.hour.astype(str) + at.dt.strftime(":%M:%S"))
        frames.append(rows)
    return pd.concat(frames, ignore_index=True).sort_values("received_at", ignore_index=True)


def deploy_retrained(training):
    active = deployment(load_model().version)
    data = prepare_features(training.sample(frac=1.0, replace=True, random_state=16))
    pipe = clone(load_model().pipe).fit(data[active["features"]], data["Is_Fraud"])
    buffer = io.BytesIO()
    joblib.dump(pipe, buffer)
    artifact = gzip.compress(buffer.getvalue(), compresslevel=9, mtime=0)
    deploy({**active, "artifact": artifact, "sha256": hashlib.sha256(artifact).hexdigest(), "passed_quality_gate": False},
           active["model_features"])
    set_mode(load_model().version, "production")
    execute("UPDATE fraud_detection.deployments SET deployed_at = :t WHERE is_active", t=RETRAIN_AT)


def replay():
    training = pd.read_csv(TRAINING_FILE, encoding_errors="replace")
    tx = make_transactions(training)
    for table in ("check_results", "fraud_cases", "scores", "job_runs", "transactions"):
        execute(f"TRUNCATE fraud_detection.{table}")
    frauds = tx[tx["Is_Fraud"] == 1].drop_duplicates(ID_COL)
    frauds[[ID_COL]].rename(columns={ID_COL: "transaction_id"}).assign(
        decision="fraud", source="investigation", note="synthetic: confirmed by investigation",
        decided_at=frauds["received_at"] + pd.Timedelta(days=LABEL_DELAY_DAYS)
    ).to_sql("fraud_cases", get_engine(), schema="fraud_detection", if_exists="append", index=False, method="multi",
             chunksize=1000)
    first_version = load_model().version
    execute("UPDATE fraud_detection.deployments SET deployed_at = :t WHERE version = :v", t=START, v=first_version)
    for hour in pd.date_range(START.floor("h"), END - pd.Timedelta(hours=1), freq="h"):
        batch = tx[(tx["received_at"] >= hour) & (tx["received_at"] < hour + pd.Timedelta(hours=1))]
        batch[FEED_COLUMNS + ["received_at"]].to_sql("transactions", get_engine(), schema="fraud_detection",
                                                    if_exists="append", index=False, method="multi", chunksize=1000)
        if hour == RETRAIN_AT:
            deploy_retrained(training)
        if hour == ROLLBACK_AT:
            activate_version(first_version)
        if not JOB_DOWN[0] <= hour < JOB_DOWN[1]:
            run_job(now=hour + pd.Timedelta(hours=1))
        if hour.hour == 23:
            results = monitoring.run_checks(hour.normalize(), now=hour + pd.Timedelta(hours=1))
            issues = results[results["status"].isin(["WARN", "FAIL"])]
            print(f"{hour:%a %d %b}: {len(batch):,} in last hour · " +
                  (" · ".join(f"{r.status} {r.check_name}" for r in issues.itertuples()) or "all PASS / INFO"), flush=True)


def live_hour(hour):
    noise = np.random.default_rng()
    n = int((4500 if hour.day_of_week >= 5 else 6000) / 24 * noise.normal(1, 0.08))
    columns = ", ".join(f't."{c}"' for c in FEED_COLUMNS)
    rows = read_sql(f"""
        SELECT {columns}, EXISTS (SELECT 1 FROM fraud_detection.fraud_cases c
                                  WHERE c.transaction_id = t."{ID_COL}" AND c.decision = 'fraud') AS is_fraud
        FROM fraud_detection.transactions t
        WHERE t.received_at >= :a AND t.received_at < :b ORDER BY random() LIMIT :n
    """, a=LIVE_POOL[0], b=LIVE_POOL[1], n=n)
    at = hour + pd.to_timedelta(noise.uniform(0, 3600, len(rows)), unit="s")
    rows = rows.assign(**{ID_COL: [str(uuid.uuid4()) for _ in range(len(rows))]}, received_at=at,
                       Transaction_Date=at.strftime("%d-%m-%Y"), Transaction_Time=at.hour.astype(str) + at.strftime(":%M:%S"))
    rows[FEED_COLUMNS + ["received_at"]].to_sql("transactions", get_engine(), schema="fraud_detection", if_exists="append",
                                               index=False, method="multi", chunksize=1000)
    frauds = rows[rows["is_fraud"]]
    pd.DataFrame({"transaction_id": frauds[ID_COL], "decision": "fraud", "source": "investigation",
                  "note": "synthetic live feed: confirmed by investigation",
                  "decided_at": frauds["received_at"] + pd.Timedelta(days=LABEL_DELAY_DAYS)}).to_sql(
        "fraud_cases", get_engine(), schema="fraud_detection", if_exists="append", index=False, method="multi")
    return len(rows)


def live(now=None):
    now = (now or pd.Timestamp.now(tz="UTC")).floor("h")
    last = pd.Timestamp(read_sql("SELECT max(received_at) AS last FROM fraud_detection.transactions")["last"].iloc[0])
    start = max(last.floor("h") + pd.Timedelta(hours=1), now - pd.Timedelta(hours=MAX_CATCH_UP_HOURS))
    hours = pd.date_range(start, now - pd.Timedelta(hours=1), freq="h")
    for hour in hours:
        n = live_hour(hour)
        if hour < hours[-1]:
            run_job(now=hour + pd.Timedelta(hours=1))
            if hour.hour == 23:
                monitoring.run_checks(hour.normalize(), now=hour + pd.Timedelta(hours=1))
        print(f"feed: {n:,} transactions for {hour:%d %b %H:%M} UTC", flush=True)
    if not len(hours):
        print("feed: up to date")


if __name__ == "__main__":
    if "--live" in sys.argv:
        live()
        sys.exit()
    if "--reset" not in sys.argv:
        sys.exit("This clears transactions, scores, fraud_cases, job_runs and check_results, then replays "
                 "1 Nov – 3 Dec 2026. Use a test database and run: python synthetic_data.py --reset")
    replay()
