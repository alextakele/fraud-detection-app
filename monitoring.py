import html
import json
import os
import re
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sqlalchemy import text

from scoring import (ID_COL, LABEL_DELAY_DAYS, MODEL_DIR, database_available, get_engine, load_model, model_card,
                     prepare_features, read_sql, score, shap_values)

MIN_ROWS = 200
MIN_FRAUDS = 30
DRIFT_BANDS = (0.10, 0.25)
FLAG_RATE_PASS = (0.02, 0.08)
FLAG_RATE_FAIL = 0.15
QUALITY_GATE_LIFT = 1.2
HIGH_AMOUNT_MAX = 0.02
OWNERS = {"Model integrity": "ML engineer", "Scoring job": "ML engineer", "Data quality": "Data engineering",
          "Drift": "Data scientist", "Output": "Data scientist", "Fairness": "Data scientist",
          "Performance": "Data scientist", "Explainability": "Data scientist"}
AGE_BANDS = ([17, 29, 44, 59, 120], ["18-29", "30-44", "45-59", "60+"])
CALENDAR_FEATURES = ["Transaction_Day", "Transaction_DayOfWeek"]


def build_reference(path="bank_transaction.csv", max_train_rows=50000):
    df = prepare_features(pd.read_csv(path, encoding_errors="replace"))
    model = load_model()
    train_idx, test_idx = train_test_split(df.index, test_size=0.20, stratify=df["Is_Fraud"], random_state=42)
    train = df.loc[train_idx, model.features].sample(min(max_train_rows, len(train_idx)), random_state=42)
    test = df.loc[test_idx, model.features]
    rows = pd.concat([
        pd.DataFrame({"role": "train", "row": train.to_dict("records"), "score": None, "label": None}),
        pd.DataFrame({"role": "test", "row": test.to_dict("records"),
                      "score": model.pipe.predict_proba(test)[:, 1], "label": df.loc[test_idx, "Is_Fraud"].values}),
    ])
    rows["row"] = rows["row"].map(lambda r: json.dumps(r, default=str))
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM fraud_detection.training_reference"))
        conn.execute(text("""
            INSERT INTO fraud_detection.training_reference (role, row, score, label)
            VALUES (:role, CAST(:row AS JSONB), :score, :label)
        """), rows.replace({np.nan: None}).to_dict("records"))
    reference_rows.cache_clear()
    print(f"training reference: {len(train):,} train rows, {len(test):,} test rows with scores")


@lru_cache(maxsize=1)
def reference_rows():
    if not database_available():
        return pd.read_csv(MODEL_DIR / "training_reference.csv")
    rows = read_sql("SELECT role, row, score, label FROM fraud_detection.training_reference")
    return pd.concat([rows[["role", "score", "label"]], pd.DataFrame(rows["row"].tolist())], axis=1)


def reference():
    rows = reference_rows()
    train = rows[rows["role"] == "train"].drop(columns=["role", "score", "label"]).reset_index(drop=True)
    return train, rows.loc[rows["role"] == "test", ["score", "label"]].reset_index(drop=True)


def test_reference():
    rows = reference_rows()
    return rows[rows["role"] == "test"].drop(columns=["role"]).reset_index(drop=True)


def feature_importance(version):
    if not database_available():
        features = pd.DataFrame(model_card()["model_features"])
    else:
        rows = read_sql("SELECT model_features FROM fraud_detection.deployments WHERE version = :v", v=version)
        features = pd.DataFrame(rows.iloc[0, 0])
    return features.set_index("feature")["shap_importance"].astype(float) if len(features) else pd.Series(dtype=float)


def bin_spec(values, categorical):
    if categorical:
        counts = values.astype(str).value_counts()
        return "cat", set(counts[counts >= 10].index)
    return "num", np.unique(np.nanquantile(values.astype(float), np.linspace(0, 1, 11)))[1:-1]


def shares(values, spec):
    kind, info = spec
    if kind == "cat":
        labels = values.astype(str).where(values.astype(str).isin(info), "Other")
    else:
        labels = pd.Series(np.searchsorted(info, values.astype(float), side="right"), index=values.index).astype(str)
    return labels.where(values.notna(), "Missing").value_counts(normalize=True)


def psi(ref_values, now_values, categorical=False):
    spec = bin_spec(ref_values, categorical)
    ref, now = shares(ref_values, spec), shares(now_values, spec)
    idx = ref.index.union(now.index)
    ref, now = ref.reindex(idx, fill_value=0).clip(lower=1e-4), now.reindex(idx, fill_value=0).clip(lower=1e-4)
    return float(((now - ref) * np.log(now / ref)).sum())


def drift_status(value):
    if value is None:
        return "INFO"
    return "PASS" if value < DRIFT_BANDS[0] else "WARN" if value < DRIFT_BANDS[1] else "FAIL"


def match_status(share):
    return "PASS" if share >= 1 else "WARN" if share >= 0.99 else "FAIL"


def check(area, name, value, status, message, detail=None):
    return {"area": area, "check_name": name, "value": None if value is None else float(value), "status": status,
            "owner": OWNERS[area], "message": message, "detail": detail}


def labels_as_of(ids, as_of):
    cases = read_sql("""
        SELECT DISTINCT ON (transaction_id) transaction_id, decision FROM fraud_detection.fraud_cases
        WHERE decision IN ('fraud', 'legit') AND decided_at <= :t ORDER BY transaction_id, decided_at DESC
    """, t=as_of)
    decision = pd.Series(ids).map(cases.set_index("transaction_id")["decision"])
    return (decision == "fraud").astype(int).values


def performance(scored, labels):
    rate = labels.mean()
    flagged = (scored["fraud_status"] == "Fraud").values
    top10 = scored["fraud_score"].rank(ascending=False, method="first") <= max(1, int(len(scored) * 0.10))
    rules = scored["triggered_rules"].fillna("None").str.split(", ").explode()
    rule_stats = {}
    for rule in sorted(set(rules) - {"None"}):
        hit = scored["triggered_rules"].fillna("").str.contains(rule, regex=False).values
        rule_stats[rule] = {"precision": float(labels[hit].mean()) if hit.any() else None,
                            "recall": float(hit[labels == 1].mean()) if labels.sum() else None}
    ap = average_precision_score(labels, scored["fraud_score"])
    return {"rows": int(len(labels)), "frauds": int(labels.sum()), "fraud_rate": float(rate), "pr_auc": float(ap),
            "lift": float(ap / rate) if rate else None, "roc_auc": float(roc_auc_score(labels, scored["fraud_score"])),
            "precision": float(labels[flagged].mean()) if flagged.any() else None,
            "recall": float(flagged[labels == 1].mean()), "top10_capture": float(labels[top10.values].sum() / labels.sum()),
            "rules": rule_stats}


def integrity_checks(model, tx, sc):
    out = []
    db_sha = read_sql("SELECT sha256 FROM fraud_detection.model")
    same = not db_sha.empty and db_sha.iloc[0, 0] == model.sha256
    out.append(check("Model integrity", "Model in database = active version", int(same), "PASS" if same else "FAIL",
                     f"active version {model.version}" if same else "the model table holds a model that is not the active version"))
    sample = sc.dropna(subset=["fraud_score"]).sample(min(200, sc["fraud_score"].notna().sum()), random_state=1)
    if len(sample):
        raw = tx.drop_duplicates(ID_COL).set_index(ID_COL).loc[sample["transaction_id"]].reset_index()
        rescored = pd.concat([score(raw[raw[ID_COL].isin(part["transaction_id"])], load_model(v), explain="none")[0]
                              .assign(saved=part.set_index("transaction_id")["fraud_score"].reindex(
                                  raw.loc[raw[ID_COL].isin(part["transaction_id"]), ID_COL]).values)
                              for v, part in sample.groupby("model_version")])
        share = float((abs(rescored["fraud_score"] - rescored["saved"]) <= 1e-6).mean())
        out.append(check("Model integrity", "Rescored = saved scores", share, match_status(share),
                         f"{share:.1%} of {len(rescored)} rescored transactions match"))
    used = sc.dropna(subset=["model_version"]).groupby("model_version")["mode"].agg(set).to_dict() or {model.version: {model.mode}}
    breaches = [int(v) for v, modes in used.items() if "production" in modes and not load_model(int(v)).passed_gate]
    out.append(check("Model integrity", "Production only after quality gate", int(not breaches), "FAIL" if breaches else "PASS",
                     f"version {', '.join(map(str, breaches))} decided in production mode with a failed quality gate" if breaches
                     else "every version used passed its quality gate or ran in shadow mode"))
    versions = sorted(sc["model_version"].dropna().astype(int).unique())
    out.append(check("Model integrity", "One model version per day", len(versions), "PASS" if len(versions) <= 1 else "WARN",
                     f"versions used: {', '.join(map(str, versions)) or 'none'}"))
    return out


def job_checks(tx, sc, runs, start, end, now):
    out = []
    window_end = min(end, now)
    first = max(start, tx["received_at"].min()) if len(tx) else start
    times = sorted([first, *pd.to_datetime(runs["started_at"], utc=True), window_end])
    longest = max(np.diff(times)).total_seconds() / 3600 if len(times) > 1 else 0
    bad_runs = runs[runs["status"].isin(["failed", "partial"])]
    status = "FAIL" if longest > 3 else "WARN" if len(bad_runs) else "PASS"
    out.append(check("Scoring job", "Job runs", longest, status,
                     f"{len(runs)} runs, longest gap {longest:.1f} h, {len(bad_runs)} failed or partial",
                     {"runs_per_hour": runs.groupby(pd.to_datetime(runs["started_at"], utc=True).dt.hour).size().to_dict(),
                      "messages": bad_runs["message"].dropna().unique().tolist()[:5]}))
    due = tx[tx["received_at"] <= now - pd.Timedelta(hours=1)].drop_duplicates(ID_COL)
    if len(due):
        scored_ids = set(sc.loc[sc["fraud_score"].notna(), "transaction_id"])
        coverage = due[ID_COL].isin(scored_ids).mean()
        out.append(check("Scoring job", "Coverage", coverage, match_status(coverage),
                         f"{coverage:.2%} of {len(due):,} transactions scored"))
    duplicates = int(tx[ID_COL].duplicated().sum())
    out.append(check("Scoring job", "Duplicate transaction ids", duplicates, "PASS" if duplicates == 0 else "FAIL",
                     f"{duplicates:,} duplicate ids"))
    history = read_sql("""
        SELECT date_trunc('day', received_at) AS day, count(*) AS n FROM fraud_detection.transactions
        WHERE received_at >= :a AND received_at < :b GROUP BY 1
        HAVING count(DISTINCT date_part('hour', received_at)) >= 20
    """, a=start - pd.Timedelta(days=7), b=start)
    if now < end:
        out.append(check("Scoring job", "Volume vs 7-day average", None, "INFO", "day not complete yet"))
    elif history.empty:
        out.append(check("Scoring job", "Volume vs 7-day average", None, "INFO", "no earlier days yet"))
    else:
        ratio = len(tx) / history["n"].mean()
        out.append(check("Scoring job", "Volume vs 7-day average", ratio, "PASS" if 0.5 <= ratio <= 2 else "WARN",
                         f"{len(tx):,} transactions = {ratio:.2f}× the 7-day average"))
    if len(sc):
        delay = (pd.to_datetime(sc["scored_at"], utc=True) - pd.to_datetime(sc["received_at"], utc=True)).dt.total_seconds() / 60
        out.append(check("Scoring job", "Scoring delay (p95 minutes)", delay.quantile(0.95), "INFO",
                         f"median {delay.median():.0f} min, p95 {delay.quantile(0.95):.0f} min"))
    if now < end and len(tx):
        hours = (now - tx["received_at"].max()).total_seconds() / 3600
        out.append(check("Scoring job", "Data freshness (hours)", hours, "PASS" if hours <= 3 else "FAIL",
                         f"latest transaction {hours:.1f} h ago"))
    return out


def quality_checks(model, prepared, unreadable):
    good = prepared[~unreadable]
    train, _ = reference()
    out = [check("Data quality", "Unreadable dates or times", int(unreadable.sum()), "PASS" if not unreadable.any() else "FAIL",
                 f"{int(unreadable.sum()):,} transactions can't be scored")]
    if good.empty:
        return out
    missing = good[model.features].isna().mean()
    out.append(check("Data quality", "Missing values (worst feature)", missing.max(), "PASS" if missing.max() <= 0.01 else "WARN",
                     f"{missing.idxmax()}: {missing.max():.2%}", missing.round(6).to_dict()))
    unseen = {f: float((~good[f].astype(str).isin([str(c) for c in cats]) & good[f].notna()).mean())
              for f, cats in model.categories.items()}
    examples = {f: good.loc[~good[f].astype(str).isin([str(c) for c in model.categories[f]]), f].astype(str)
                .value_counts().head(3).to_dict() for f in unseen if unseen[f] > 0}
    worst = max(unseen, key=unseen.get)
    out.append(check("Data quality", "Unseen categories (worst feature)", unseen[worst], "PASS" if unseen[worst] <= 0.01 else "WARN",
                     f"{worst}: {unseen[worst]:.2%}", {"share": unseen, "examples": examples}))
    numeric = [f for f in model.features if f not in model.categories and f in train]
    outside = {f: float(((good[f] < train[f].min()) | (good[f] > train[f].max())).mean()) for f in numeric}
    worst = max(outside, key=outside.get)
    out.append(check("Data quality", "Outside training range (worst feature)", outside[worst], "INFO",
                     f"{worst}: {outside[worst]:.2%}", outside))
    return out


def drift_checks(model, good, sc, start):
    out = []
    train, test = reference()
    if len(good) < MIN_ROWS:
        return [check("Drift", "Feature drift (worst CSI)", None, "INFO", f"too few rows ({len(good)})")]
    features = [f for f in model.features if f not in CALENDAR_FEATURES]
    csi = pd.Series({f: psi(train[f], good[f], f in model.categories) for f in features})
    importance = feature_importance(model.version).reindex(features).fillna(0)
    weighted = float((importance * csi).sum() / importance.sum()) if importance.sum() else None
    out.append(check("Drift", "Feature drift (worst CSI)", csi.max(), drift_status(csi.max()),
                     f"{csi.idxmax()}: {csi.max():.3f}; {int((csi > DRIFT_BANDS[1]).sum())} drifted", csi.round(6).to_dict()))
    out.append(check("Drift", "Importance-weighted drift", weighted, drift_status(weighted), f"{weighted:.3f}"))
    scores = sc["fraud_score"].dropna()
    if len(scores) >= MIN_ROWS:
        value = psi(test["score"], scores)
        out.append(check("Drift", "Score PSI vs test set", value, drift_status(value), f"{value:.3f}"))
    if len(scores) >= MIN_ROWS and start is not None:
        previous = read_sql("""
            SELECT fraud_score FROM fraud_detection.scores
            WHERE source = 'job' AND fraud_score IS NOT NULL AND received_at >= :a AND received_at < :b
        """, a=start - pd.Timedelta(days=1), b=start)["fraud_score"]
        if len(previous) >= MIN_ROWS:
            value = psi(previous, scores)
            out.append(check("Drift", "Score PSI vs day before", value, drift_status(value), f"{value:.3f}"))
    return out


def output_checks(model, good, sc):
    scored = sc.dropna(subset=["fraud_score"]).drop_duplicates("transaction_id")
    if scored.empty:
        return []
    rate = (scored["fraud_status"] == "Fraud").mean()
    status = "PASS" if FLAG_RATE_PASS[0] <= rate <= FLAG_RATE_PASS[1] else "FAIL" if rate > FLAG_RATE_FAIL else "WARN"
    rules = scored["triggered_rules"].fillna("None").str.split(", ").explode()
    rule_rates = (rules[rules != "None"].value_counts() / len(scored)).round(6).to_dict()
    out = [check("Output", "Fraud flag rate", rate, status, f"{rate:.2%} flagged as Fraud", rule_rates),
           check("Output", "High Amount rule rate", rule_rates.get("High Amount", 0.0),
                 "PASS" if rule_rates.get("High Amount", 0.0) <= HIGH_AMOUNT_MAX else "WARN",
                 f"{rule_rates.get('High Amount', 0.0):.2%} (threshold = training 99th percentile, so about 1%)")]
    merged = scored.merge(good[[ID_COL, "Gender", "Age"]].drop_duplicates(ID_COL), left_on="transaction_id", right_on=ID_COL)
    merged["flagged"] = merged["fraud_status"] == "Fraud"
    merged["age_band"] = pd.cut(merged["Age"], AGE_BANDS[0], labels=AGE_BANDS[1]).astype(str)
    by_gender = merged.groupby("Gender")["flagged"].mean()
    by_age = merged.groupby("age_band")["flagged"].mean()
    ratio = by_gender.max() / by_gender.min() if by_gender.min() > 0 else None
    out.append(check("Fairness", "Flag rate ratio by gender", ratio, "INFO",
                     " · ".join(f"{g} {r:.2%}" for g, r in by_gender.items()),
                     {"gender": by_gender.round(6).to_dict(), "age_band": by_age.round(6).to_dict()}))
    return out


def performance_checks(start, as_of):
    window_end = start - pd.Timedelta(days=LABEL_DELAY_DAYS - 1)
    window_start = window_end - pd.Timedelta(days=7)
    scored = read_sql("""
        SELECT DISTINCT ON (transaction_id) transaction_id, fraud_score, fraud_status, triggered_rules
        FROM fraud_detection.scores WHERE source = 'job' AND fraud_score IS NOT NULL
          AND received_at >= :a AND received_at < :b ORDER BY transaction_id, scored_at DESC
    """, a=window_start, b=window_end)
    period = f"{window_start:%d %b}–{window_end - pd.Timedelta(days=1):%d %b}"
    if scored.empty:
        return [check("Performance", "PR-AUC lift (labelled week)", None, "INFO", f"no matured transactions yet ({period})")]
    labels = labels_as_of(scored["transaction_id"], as_of)
    if labels.sum() < MIN_FRAUDS:
        return [check("Performance", "PR-AUC lift (labelled week)", None, "INFO",
                      f"too few confirmed frauds ({int(labels.sum())}) for {period}")]
    stats = performance(scored, labels)
    stats["period"] = period
    return [check("Performance", "PR-AUC lift (labelled week)", stats["lift"],
                  "PASS" if stats["lift"] >= QUALITY_GATE_LIFT else "WARN",
                  f"{period}: lift {stats['lift']:.2f} (gate {QUALITY_GATE_LIFT}), recall {stats['recall']:.1%}", stats)]


def explain_checks(model, good):
    if len(good) < MIN_ROWS:
        return []
    values, _ = shap_values(model, good.sample(300, random_state=1) if len(good) > 300 else good)
    live = values.abs().mean()
    training = feature_importance(model.version).reindex(live.index)
    rho = spearmanr(live, training).statistic if training.notna().all() else None
    shared = len(set(live.nlargest(3).index) & set(training.nlargest(3).index))
    return [check("Explainability", "Drivers vs training (Spearman)", rho, "INFO" if rho is None else "PASS" if rho >= 0.8 else "WARN",
                  f"rank correlation {rho:.2f}, {shared} of top 3 shared" if rho is not None else "no training importance",
                  {"live": live.round(6).to_dict(), "training": training.round(6).to_dict()})]


def run_checks(day, now=None):
    start = pd.Timestamp(day).tz_localize("UTC") if pd.Timestamp(day).tz is None else pd.Timestamp(day)
    start, end = start.normalize(), start.normalize() + pd.Timedelta(days=1)
    now = min(now or pd.Timestamp.now(tz="UTC"), end)
    tx = read_sql("SELECT * FROM fraud_detection.transactions WHERE received_at >= :a AND received_at < :b AND received_at <= :n",
                  a=start, b=end, n=now)
    if tx.empty:
        return pd.DataFrame()
    tx["received_at"] = pd.to_datetime(tx["received_at"], utc=True)
    sc = read_sql("""
        SELECT DISTINCT ON (transaction_id) * FROM fraud_detection.scores
        WHERE source = 'job' AND received_at >= :a AND received_at < :b ORDER BY transaction_id, scored_at DESC
    """, a=start, b=end)
    runs = read_sql("SELECT * FROM fraud_detection.job_runs WHERE started_at > :a AND started_at <= :b", a=start, b=end)
    model = load_model()
    prepared = prepare_features(tx)
    unreadable = prepared["Transaction_Date"].isna() | prepared["Transaction_Hour"].isna()
    good = prepared[~unreadable]
    results = (integrity_checks(model, tx, sc) + job_checks(tx, sc, runs, start, end, now)
               + quality_checks(model, prepared, unreadable) + drift_checks(model, good, sc, start)
               + output_checks(model, good, sc) + performance_checks(start, now) + explain_checks(model, good))
    save_checks(start.date(), results)
    return pd.DataFrame(results)


def save_checks(day, results):
    rows = [{**r, "check_date": day, "detail": json.dumps(r["detail"], default=float) if r["detail"] is not None else None}
            for r in results]
    with get_engine().begin() as conn:
        conn.execute(text("""
            INSERT INTO fraud_detection.check_results
                (check_date, area, check_name, value, status, owner, message, detail, computed_at)
            VALUES (:check_date, :area, :check_name, :value, :status, :owner, :message, CAST(:detail AS JSONB), now())
            ON CONFLICT (check_date, check_name) DO UPDATE SET
                area = EXCLUDED.area, value = EXCLUDED.value, owner = EXCLUDED.owner, message = EXCLUDED.message,
                detail = EXCLUDED.detail, computed_at = now(),
                notified_at = CASE WHEN fraud_detection.check_results.status <> EXCLUDED.status
                                   THEN NULL ELSE fraud_detection.check_results.notified_at END,
                ack_status = CASE WHEN fraud_detection.check_results.status <> EXCLUDED.status
                                  THEN NULL ELSE fraud_detection.check_results.ack_status END,
                status = EXCLUDED.status
        """), rows)



ACTIONS = {"Model integrity": "check the active version and roll back if needed",
           "Scoring job": "check the hourly job and rerun missed hours",
           "Data quality": "check what changed in the source feed",
           "Drift": "compare drifted features with training; retrain if it lasts 3+ days",
           "Output": "review flagged cases and the rule thresholds",
           "Performance": "review the threshold or retrain",
           "Explainability": "check which drivers changed",
           "Fairness": "review flag rates by group"}
CRITICAL_RULE = "High Amount"
CRITICAL_MIN = 5
SPIKE_RATIO = 1.5
SPIKE_MIN_FRAUDS = 10
TELEGRAM_LIMIT = 4000
MAX_LINES = 5


def short(x):
    x = float(x or 0)
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= size:
            return f"{x / size:.1f}{unit}"
    return f"{x:,.0f}"


def table(header, rows, widths, align):
    fmt = lambda cells: "  ".join(str(c)[:w].ljust(w) if a == "l" else str(c)[:w].rjust(w)
                                  for c, w, a in zip(cells, widths, align)).rstrip()
    return [fmt(header)] + [fmt(r) for r in rows]


def teams_card(message):
    body = [{"type": "TextBlock", "text": message["title"], "weight": "bolder", "size": "medium", "wrap": True,
             "color": {"FAIL": "attention", "ALERT": "attention", "WARN": "warning", "OK": "good"}.get(message["level"], "default")}]
    for heading, lines, *kind in message["sections"]:
        if heading:
            body.append({"type": "TextBlock", "text": heading, "weight": "bolder", "wrap": True, "spacing": "medium"})
        mono = {"fontType": "Monospace"} if kind else {}
        body += [{"type": "TextBlock", "text": line, "wrap": True, "spacing": "none", **mono} for line in lines]
    card = {"type": "AdaptiveCard", "version": "1.4", "$schema": "http://adaptivecards.io/schemas/adaptive-card.json", "body": body}
    return {**card, "attachments": [{"contentType": "application/vnd.microsoft.card.adaptive", "content": card}]}


def telegram_text(message):
    esc = lambda t: html.escape(t, quote=False)
    parts = [f"<b>{esc(message['title'])}</b>"]
    for heading, lines, *kind in message["sections"]:
        body = f"<pre>{esc(chr(10).join(lines))}</pre>" if kind else "\n".join(esc(line) for line in lines)
        parts.append((f"\n<b>{esc(heading)}</b>\n" if heading else "") + body)
    text_ = "\n".join(parts)
    return text_ if len(text_) <= TELEGRAM_LIMIT else text_[:TELEGRAM_LIMIT].rsplit("\n", 1)[0] + "\n…"


def channels():
    return {"Teams": bool(os.getenv("TEAMS_WEBHOOK_URL")),
            "Telegram": bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))}


def send(messages):
    sent = []
    if os.getenv("TEAMS_WEBHOOK_URL"):
        for message in messages:
            requests.post(os.getenv("TEAMS_WEBHOOK_URL"), json=teams_card(message), timeout=15).raise_for_status()
        sent.append("Teams")
    if channels()["Telegram"]:
        url = f"https://api.telegram.org/bot{os.getenv('TELEGRAM_BOT_TOKEN')}/sendMessage"
        for message in messages:
            requests.post(url, json={"chat_id": os.getenv("TELEGRAM_CHAT_ID"), "text": telegram_text(message),
                                     "parse_mode": "HTML", "disable_web_page_preview": True}, timeout=15).raise_for_status()
        sent.append("Telegram")
    return sent


def send_test():
    return send([{"title": "Fraud monitoring · test message", "level": "INFO",
                  "sections": [(None, ["Alerts from the fraud detection system will arrive here."])]}])


def _active_model():
    active = read_sql("SELECT version, mode FROM fraud_detection.deployments WHERE is_active")
    return f"model v{active['version'].iloc[0]} ({active['mode'].iloc[0]})" if len(active) else "no active model"


def _scored(where, **params):
    return read_sql(f"""
        SELECT s.transaction_id, s.fraud_score, s.fraud_status, s.triggered_rules, s.received_at, s.run_id,
               t."Transaction_Amount" AS amount, t."Merchant_Category" AS merchant
        FROM fraud_detection.scores s
        LEFT JOIN LATERAL (SELECT "Transaction_Amount", "Merchant_Category" FROM fraud_detection.transactions
                           WHERE "Transaction_ID" = s.transaction_id LIMIT 1) t ON TRUE
        WHERE s.source = 'job' AND {where}
    """, **params)


def _top_cases(frauds):
    frauds = frauds.assign(amount=frauds["amount"].fillna(0))
    top = frauds.assign(loss=frauds["fraud_score"] * frauds["amount"]).nlargest(MAX_LINES, "loss")
    return table(["Time", "Merchant", "Amount", "Score"],
                 [[f"{r.received_at:%H:%M}", r.merchant or "-", f"{r.amount:,.0f}", f"{r.fraud_score:.2f}"] for r in top.itertuples()],
                 [5, 13, 9, 5], "llrr")


def _new_issues(day):
    checks = read_sql("SELECT * FROM fraud_detection.check_results WHERE check_date = :d", d=day)
    return checks[checks["status"].isin(["FAIL", "WARN"]) & checks["notified_at"].isna()
                  & (checks["ack_status"].fillna("") != "snoozed")]


CHECK_SPEC = {
    "Coverage": ("Coverage", "pct", "100%"), "Fraud flag rate": ("Flag rate", "pct", "2-8%"),
    "Score PSI vs test set": ("Score PSI", "num", "< 0.10"), "Feature drift (worst CSI)": ("Feature drift", "num", "< 0.10"),
    "PR-AUC lift (labelled week)": ("PR-AUC lift", "x", ">= 1.2"), "Importance-weighted drift": ("Weighted drift", "num", "< 0.10"),
    "Score PSI vs day before": ("PSI vs day before", "num", "< 0.10"), "High Amount rule rate": ("High Amount rate", "pct", "<= 2%"),
    "Job runs": ("Failed job runs", "failed", "0"), "Duplicate transaction ids": ("Duplicate ids", "int", "0"),
    "Volume vs 7-day average": ("Volume vs 7d", "x", "0.5-2x"), "Unreadable dates or times": ("Unreadable rows", "int", "0"),
    "Missing values (worst feature)": ("Missing values", "pct", "<= 1%"), "Unseen categories (worst feature)": ("Unseen values", "pct", "<= 1%"),
    "Drivers vs training (Spearman)": ("Drivers vs train", "num", ">= 0.80"), "Rescored = saved scores": ("Rescore match", "pct", "100%"),
    "Model in database = active version": ("Active model", "ok", "match"), "Production only after quality gate": ("Quality gate", "ok", "passed"),
    "One model version per day": ("Versions per day", "int", "1")}
KEY_CHECKS = ["Coverage", "Fraud flag rate", "Score PSI vs test set", "Feature drift (worst CSI)", "PR-AUC lift (labelled week)"]


def show_value(check_name, value, message=""):
    kind = CHECK_SPEC.get(check_name, (None, "num"))[1]
    if kind == "failed":
        found = re.search(r"(\d+) failed", message or "")
        return found.group(1) if found else "0"
    if value is None or pd.isna(value):
        return "-"
    return {"pct": f"{value:.2%}", "num": f"{value:.3f}", "x": f"{value:.2f}x", "h": f"{value:.1f} h", "int": f"{value:,.0f}",
            "ok": "yes" if value else "no"}[kind]


def health_frame(day):
    day = pd.Timestamp(day).date()
    history = read_sql("""SELECT check_date, area, check_name, value, status, message, owner FROM fraud_detection.check_results
                          WHERE check_date > :a AND check_date <= :d ORDER BY check_date""", a=day - pd.Timedelta(days=30), d=day)
    today = history[history["check_date"] == day].copy()
    if today.empty:
        return today

    def since(name):
        streak = None
        for r in history[history["check_name"] == name].iloc[::-1].itertuples():
            if r.status not in ("WARN", "FAIL"):
                break
            streak = r.check_date
        return "-" if streak is None else "new" if streak == day else f"{pd.Timestamp(streak):%d %b}"
    today["since"] = today["check_name"].map(since)
    today["short"] = today["check_name"].map(lambda n: CHECK_SPEC.get(n, (n[:16],))[0])
    today["shown"] = [show_value(n, v, m) for n, v, m in zip(today["check_name"], today["value"], today["message"])]
    today["limit"] = today["check_name"].map(lambda n: CHECK_SPEC.get(n, (None, None, "-"))[2])
    today["rank"] = today["status"].map({"FAIL": 0, "WARN": 1}).fillna(2) + (~today["check_name"].isin(KEY_CHECKS)) * 0.5
    issues = today["status"].isin(["WARN", "FAIL"])
    return today[issues | today["check_name"].isin(KEY_CHECKS)].sort_values("rank")


def health_rows(day):
    frame = health_frame(day)
    if frame.empty:
        return [], []
    rows = table(["Check", "Value", "Limit", "Status", "Since"],
                 [[r.short, r.shown, r.limit, r.status, r.since] for r in frame.itertuples()][:7], [16, 8, 7, 6, 6], "lrrll")
    rows = [rows[0]] + [r for r in rows[1:]]
    reasons = [f"{r.short}: {r.message[:70]}" for r in frame[frame["status"].isin(["WARN", "FAIL"])].itertuples()][:3]
    return rows, reasons


def daily_report(day, new=None):
    day = pd.Timestamp(day)
    checks = read_sql("SELECT area, check_name, status, message, owner FROM fraud_detection.check_results WHERE check_date = :d",
                      d=day.date())
    previous = read_sql("SELECT check_name, status FROM fraud_detection.check_results WHERE check_date = :d",
                        d=(day - pd.Timedelta(days=1)).date())
    week = _scored("s.received_at >= :start AND s.received_at < :end", start=day - pd.Timedelta(days=7), end=day + pd.Timedelta(days=1))
    week["day"] = week["received_at"].dt.tz_convert(None).dt.normalize()
    today, before = week[week["day"] == day], week[week["day"] < day]
    rate = lambda d, status: (d["fraud_status"] == status).sum() / max((d["fraud_status"] != "Not scored").sum(), 1)
    frauds = today[today["fraud_status"] == "Fraud"]
    worst = "FAIL" if (checks["status"] == "FAIL").any() else "WARN" if (checks["status"] == "WARN").any() else "PASS"
    usual = len(before) / max(before["day"].nunique(), 1)

    sections = [(None, [f"Status: {worst} · {_active_model()}"]),
                ("Activity", table(["", "Day", "Usual"], [
                    ["Transactions", f"{len(today):,}", f"{usual:,.0f}"],
                    ["Fraud rate", f"{rate(today, 'Fraud'):.2%}", f"{rate(before, 'Fraud'):.2%}"],
                    ["Warning rate", f"{rate(today, 'Warning'):.2%}", f"{rate(before, 'Warning'):.2%}"],
                    ["Flagged amount", short(frauds["amount"].sum()), ""],
                    ["Expected loss", short((frauds["fraud_score"] * frauds["amount"]).sum()), ""]], [14, 8, 8], "lrr"), "table")]
    if len(frauds):
        sections.append(("Top cases by expected loss", _top_cases(frauds), "table"))
    counts = checks["status"].value_counts()
    issues = checks[checks["status"].isin(["FAIL", "WARN"])].sort_values("status")
    rows, reasons = health_rows(day)
    sections.append((f"Model health · {len(checks)} checks: {counts.get('PASS', 0)} pass, {counts.get('WARN', 0)} warn, "
                     f"{counts.get('FAIL', 0)} fail", rows, "table"))
    resolved = previous[previous["status"].isin(["FAIL", "WARN"])].merge(checks[checks["status"] == "PASS"], on="check_name")
    why = reasons + (["Resolved: " + ", ".join(resolved["check_name"].head(3))] if len(resolved) else [])
    if why:
        sections.append(("Reasons", why))
    if len(issues):
        sections.append(("Next steps", [f"{OWNERS.get(a, 'Owner')}: {ACTIONS.get(a, 'investigate')}"
                                          for a in issues.drop_duplicates("area")["area"]][:3]))
    return {"title": f"Fraud report · {day:%a %d %b}", "level": "INFO" if worst == "PASS" else worst, "sections": sections}


def alert_message(day, new):
    frame = health_frame(day)
    frame = frame[frame["check_name"].isin(new["check_name"])]
    rows = table(["Check", "Value", "Limit", "Status", "Since"],
                 [[r.short, r.shown, r.limit, r.status, r.since] for r in frame.itertuples()][:MAX_LINES], [16, 8, 7, 6, 6], "lrrll")
    owners = [f"{OWNERS.get(a, 'Owner')}: {ACTIONS.get(a, 'investigate')}" for a in new.drop_duplicates("area")["area"]][:3]
    level = "FAIL" if (new["status"] == "FAIL").any() else "WARN"
    return {"title": f"Monitoring alert · {pd.Timestamp(day):%d %b}", "level": level,
            "sections": [(None, [f"{len(new)} new issue(s) · {_active_model()}"]), (None, rows, "table"),
                         ("Reasons", [f"{r.short}: {r.message[:70]}" for r in frame.itertuples()][:3]), ("Next steps", owners)]}


def notify(day, send_summary=True):
    new = _new_issues(day)
    if send_summary:
        messages = [daily_report(day, new)]
    else:
        messages = [alert_message(day, new)] if len(new) else []
    if not messages or not any(channels().values()):
        return messages
    send(messages)
    if len(new):
        with get_engine().begin() as conn:
            conn.execute(text("""
                UPDATE fraud_detection.check_results SET notified_at = now()
                WHERE check_date = :d AND check_name = ANY(:names)
            """), {"d": day, "names": new["check_name"].tolist()})
    return messages


def hourly_alert(run_id, force=False):
    run = read_sql("SELECT * FROM fraud_detection.job_runs WHERE run_id = :id", id=run_id).iloc[0]
    at = pd.Timestamp(run["started_at"])
    batch = _scored("s.run_id = :id", id=int(run_id))
    usual = read_sql("""
        SELECT count(*) FILTER (WHERE fraud_status <> 'Not scored') AS n, count(*) FILTER (WHERE fraud_status = 'Fraud') AS f,
               count(*) FILTER (WHERE fraud_status = 'Fraud' AND triggered_rules LIKE '%High Amount%') AS h,
               count(DISTINCT run_id) AS runs
        FROM fraud_detection.scores
        WHERE source = 'job' AND run_id <> :id AND scored_at >= :start AND scored_at < :at
          AND extract(hour FROM scored_at AT TIME ZONE 'UTC') = :hour
    """, id=int(run_id), start=at - pd.Timedelta(days=7), at=at, hour=at.tz_convert("UTC").hour).iloc[0]
    frauds = batch[batch["fraud_status"] == "Fraud"]
    scored = (batch["fraud_status"] != "Not scored").sum()
    rate, usual_rate = len(frauds) / max(scored, 1), (usual["f"] / usual["n"]) if usual["n"] else None
    critical = frauds[frauds["triggered_rules"].fillna("").str.contains(CRITICAL_RULE)]
    signals = []
    previous = read_sql("SELECT status FROM fraud_detection.job_runs WHERE run_id < :id ORDER BY run_id DESC LIMIT 1", id=int(run_id))
    already_failing = len(previous) and previous["status"].iloc[0] in ("failed", "partial")
    if run["status"] in ("failed", "partial") and not already_failing:
        signals.append(f"Scoring job {run['status']}: {str(run['message'])[:120]} (sent once until it recovers)")
    if usual_rate and len(frauds) >= SPIKE_MIN_FRAUDS and rate >= SPIKE_RATIO * usual_rate:
        signals.append(f"Spike: {len(frauds)} of {scored:,} flagged ({rate:.1%} vs {usual_rate:.1%} usual, {rate / usual_rate:.1f}x)")
    if len(critical) >= CRITICAL_MIN:
        signals.append(f"High amount: {len(critical)} fraud flags in one hour, total {short(critical['amount'].sum())}")
    if not signals and not force:
        return []
    runs = max(int(usual["runs"]), 1)
    stats = table(["", "This hour", "Usual"], [
        ["Transactions scored", f"{scored:,}", f"{usual['n'] / runs:,.0f}"],
        ["Fraud flags", f"{len(frauds):,}", f"{usual['f'] / runs:,.1f}"],
        ["Fraud rate", f"{rate:.1%}", f"{usual_rate:.1%}" if usual_rate is not None else "-"],
        ["High-amount frauds", f"{len(critical):,}", f"{usual['h'] / runs:,.1f}"],
        ["Not scored", f"{(batch['fraud_status'] == 'Not scored').sum():,}", "-"]], [19, 9, 7], "lrr")
    sections = [("Reason", signals or ["No critical signal in this hour."]),
                ("Statistics · same hour, last 7 days as usual", stats, "table")]
    if len(frauds):
        sections.append(("Top cases by expected loss", _top_cases(frauds), "table"))
    sections.append((None, [f"Review on the Fraud alerts page · {_active_model()}"]))
    message = {"title": f"Fraud alert · {at.tz_convert('UTC'):%d %b %H:%M} UTC", "level": "ALERT" if signals else "INFO",
               "sections": sections}
    if any(channels().values()):
        send([message])
    return [message]


def export_model(train_rows=5000, test_rows=20000):
    active = read_sql("SELECT * FROM fraud_detection.deployments WHERE is_active").iloc[0].to_dict()
    MODEL_DIR.mkdir(exist_ok=True)
    blob = bytes(active["artifact"])
    (MODEL_DIR / "fraud_model.joblib.gz").write_bytes(blob)
    card = {k: active[k] for k in ("version", "algorithm", "balancing", "sha256", "features", "threshold", "warning_threshold",
                                   "rule_settings", "metrics", "passed_quality_gate", "mode", "library_versions",
                                   "trained_on_rows", "model_features")}
    card.update(deployed_at=str(active["deployed_at"]), exported_at=str(pd.Timestamp.now(tz="UTC")))
    (MODEL_DIR / "model_card.json").write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    rows = reference_rows()
    sample = pd.concat([rows[rows["role"] == "train"].sample(min(train_rows, (rows["role"] == "train").sum()), random_state=42),
                        rows[rows["role"] == "test"].sample(min(test_rows, (rows["role"] == "test").sum()), random_state=42)])
    sample.to_csv(MODEL_DIR / "training_reference.csv", index=False)
    size = len(blob) / 1e6
    print(f"exported version {card['version']} ({card['mode']}) to {MODEL_DIR}: model {size:.1f} MB, "
          f"{len(sample):,} reference rows" + ("  WARNING: over 95 MB, use Git LFS" if size > 95 else ""))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    if command == "reference":
        build_reference(sys.argv[2] if len(sys.argv) > 2 else "bank_transaction.csv")
    elif command == "export":
        export_model()
    else:
        day = (pd.Timestamp(sys.argv[2]) if len(sys.argv) > 2
               else pd.Timestamp.now(tz="UTC").normalize().tz_localize(None) - pd.Timedelta(days=1))
        results = run_checks(day)
        if len(results):
            print(day.date(), results[["status", "check_name", "message"]].to_string(index=False), sep="\n")
            notify(day.date())
