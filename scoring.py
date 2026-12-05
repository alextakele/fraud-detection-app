import gzip
import hashlib
import io
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from dotenv import load_dotenv
from sklearn.pipeline import Pipeline
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import URL, make_url

load_dotenv(Path(__file__).with_name(".env"))
MODEL_DIR = Path(__file__).with_name("models")

ID_COL = "Transaction_ID"
FEED_COLUMNS = [ID_COL, "Gender", "Age", "State", "City", "Account_Type", "Transaction_Date", "Transaction_Time",
                "Transaction_Amount", "Transaction_Type", "Merchant_Category", "Account_Balance", "Transaction_Device",
                "Transaction_Location", "Device_Type", "Transaction_Description"]
ENGINEERED = ["Transaction_Day", "Transaction_DayOfWeek", "Transaction_Hour", "Amount_to_Balance"]
LABEL_DELAY_DAYS = 14
AUDIT_SHARE = 0.01
SHAP_BACKGROUND_ROWS = 50
RANDOM_STATE = 42


@lru_cache
@lru_cache
def get_engine():
    if os.getenv("DATABASE_URL"):
        url = make_url(os.getenv("DATABASE_URL")).set(drivername="postgresql+psycopg2")
    else:
        url = URL.create("postgresql+psycopg2", username=os.getenv("PGUSER", "postgres"), password=os.getenv("PGPASSWORD"),
                         host=os.getenv("PGHOST", "localhost"), port=int(os.getenv("PGPORT", "5432")),
                         database=os.getenv("PGDATABASE", "Tibora_AI"))
    engine = create_engine(url, pool_pre_ping=True, pool_recycle=240, connect_args={"connect_timeout": 10})

    @event.listens_for(engine, "connect")
    def use_utc(connection, _):
        with connection.cursor() as cursor:
            cursor.execute("SET TIME ZONE 'UTC'")
        connection.commit()

    return engine


@lru_cache
def database_available():
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1 FROM fraud_detection.deployments LIMIT 1"))
        return True
    except Exception:
        return False


def model_card():
    return json.loads((MODEL_DIR / "model_card.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_file():
    card = model_card()
    blob = (MODEL_DIR / "fraud_model.joblib.gz").read_bytes()
    if hashlib.sha256(blob).hexdigest() != card["sha256"]:
        raise ValueError("models/fraud_model.joblib.gz does not match the hash in models/model_card.json")
    pipe = joblib.load(io.BytesIO(gzip.decompress(blob)))
    return Model(int(card["version"]), card["sha256"], pipe, list(card["features"]), float(card["threshold"]),
                 float(card["warning_threshold"]), card["rule_settings"], card["mode"], bool(card["passed_quality_gate"]))


def read_sql(query, **params):
    return pd.read_sql(text(query), get_engine(), params=params)


def execute(query, **params):
    with get_engine().begin() as conn:
        conn.execute(text(query), params)


def prepare_features(data):
    out = data.copy()
    dates = pd.to_datetime(out["Transaction_Date"].astype(str).str.strip(), format="mixed", dayfirst=True, errors="coerce")
    times = pd.to_datetime(out["Transaction_Time"].astype(str).str.strip(), format="%H:%M:%S", errors="coerce")
    out["Transaction_Date"] = dates
    out["Transaction_Day"] = dates.dt.day
    out["Transaction_DayOfWeek"] = dates.dt.day_of_week
    out["Transaction_Hour"] = times.dt.hour
    out["Amount_to_Balance"] = out["Transaction_Amount"] / out["Account_Balance"].replace(0, np.nan)
    return out


def apply_rules(data, settings):
    start, end = settings["office_hours"]
    return pd.DataFrame({
        "High Amount": data["Transaction_Amount"] > settings["high_amount"],
        "Off Hours": (data["Transaction_Hour"] < start) | (data["Transaction_Hour"] > end),
        "Overdraft": data["Transaction_Amount"] > data["Account_Balance"],
        "Suspicious Description": data["Transaction_Description"].str.lower().str.contains("|".join(settings["keywords"])),
        "High Savings Transfer": (data["Account_Type"] == "Savings") & (data["Transaction_Amount"] > settings["savings_limit"]),
    }, index=data.index)


@dataclass
class Model:
    version: int
    sha256: str
    pipe: Pipeline
    features: list
    threshold: float
    warning_threshold: float
    rules: dict
    mode: str
    passed_gate: bool

    @property
    def categories(self):
        encoder = self.pipe.named_steps["encoder"]
        return dict(zip(encoder.transformers_[0][2], encoder.named_transformers_["cat"].categories_))

    @property
    def cat_features(self):
        return [f for f in self.features if f in self.categories]


@lru_cache(maxsize=8)
def _load_version(version):
    row = read_sql("""
        SELECT version, sha256, artifact, features, threshold, warning_threshold, rule_settings, mode, passed_quality_gate
        FROM fraud_detection.deployments WHERE version = :v
    """, v=version).iloc[0]
    blob = bytes(row["artifact"])
    if hashlib.sha256(blob).hexdigest() != row["sha256"]:
        raise ValueError(f"Model version {version}: artifact hash mismatch")
    pipe = joblib.load(io.BytesIO(gzip.decompress(blob)))
    return Model(int(row["version"]), row["sha256"], pipe, list(row["features"]), float(row["threshold"]),
                 float(row["warning_threshold"]), row["rule_settings"], row["mode"], bool(row["passed_quality_gate"]))


def load_model(version=None):
    if not database_available():
        return _load_file()
    if version is None:
        active = read_sql("SELECT version, mode FROM fraud_detection.deployments WHERE is_active")
        if active.empty:
            raise LookupError("No active model: run the notebook, then database.sql")
        version = int(active.loc[0, "version"])
        model = _load_version(version)
        model.mode = active.loc[0, "mode"]
        return model
    return _load_version(int(version))


@lru_cache(maxsize=1)
def _training_sample():
    if not database_available():
        reference = pd.read_csv(MODEL_DIR / "training_reference.csv")
        return reference[reference["role"] == "train"].drop(columns=["role", "score", "label"]).head(2000)
    rows = read_sql("SELECT row FROM fraud_detection.training_reference WHERE role = 'train' ORDER BY md5(row::text) LIMIT 2000")
    return pd.DataFrame(rows["row"].tolist())


def shap_values(model, X):
    encoder, estimator = model.pipe.named_steps["encoder"], model.pipe.named_steps["model"]
    reference = _training_sample()
    background = reference if not reference.empty else X
    background = background.sample(min(SHAP_BACKGROUND_ROWS, len(background)), random_state=RANDOM_STATE)
    X_enc, background_enc = encoder.transform(X[model.features]), encoder.transform(background[model.features])
    columns, cat_cols = list(X_enc.columns), model.cat_features
    last = estimator.steps[-1][1] if isinstance(estimator, Pipeline) else estimator
    if isinstance(estimator, Pipeline) and hasattr(last, "estimators_"):
        prep = estimator[:-1]
        dense = lambda m: m.toarray() if hasattr(m, "toarray") else np.asarray(m)
        exp = shap.TreeExplainer(last, data=dense(prep.transform(background_enc)), feature_perturbation="interventional",
                                 model_output="probability")(dense(prep.transform(X_enc)), check_additivity=False)
        values = exp.values[:, :, 1] if exp.values.ndim == 3 else exp.values
        base = np.asarray(exp.base_values)
        base = base[:, 1] if base.ndim == 2 else base
        names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
        owners = [max((c for c in columns if n == c or n.startswith(c + "_")), key=len) for n in names]
        values = pd.DataFrame(values, columns=owners).T.groupby(level=0).sum().T[columns].values
    else:
        def predict(v):
            frame = pd.DataFrame(v, columns=columns)
            frame[cat_cols] = frame[cat_cols].round().astype(int)
            return estimator.predict_proba(frame)[:, 1]
        exp = shap.Explainer(predict, shap.maskers.Independent(background_enc, max_samples=len(background_enc)),
                             feature_names=columns, seed=RANDOM_STATE)(X_enc, silent=True)
        values, base = exp.values, exp.base_values
    base = np.ravel(base)
    base = np.full(len(X), base[0]) if base.size == 1 else base
    return pd.DataFrame(values, columns=columns, index=X.index), base


_lime_explainers = {}


def lime_explanation(model, prepared_row, top_k=8, samples=3000):
    from lime.lime_tabular import LimeTabularExplainer
    encoder, estimator = model.pipe.named_steps["encoder"], model.pipe.named_steps["model"]
    row = encoder.transform(prepared_row[model.features])
    columns, cat_cols = list(row.columns), model.cat_features
    if model.version not in _lime_explainers:
        reference = _training_sample()
        train = encoder.transform((reference if not reference.empty else prepared_row)[model.features])
        cat_idx = [columns.index(f) for f in cat_cols]
        _lime_explainers[model.version] = LimeTabularExplainer(
            train[columns].values, feature_names=columns, class_names=["No fraud", "Fraud"], categorical_features=cat_idx,
            categorical_names={i: [str(v) for v in model.categories[columns[i]]] + ["unseen in training"] for i in cat_idx},
            discretize_continuous=True, discretizer="decile", mode="classification", random_state=RANDOM_STATE)

    def predict(values):
        frame = pd.DataFrame(values, columns=columns)
        frame[cat_cols] = frame[cat_cols].round().astype(int)
        return estimator.predict_proba(frame)

    exp = _lime_explainers[model.version].explain_instance(row.values[0], predict, num_features=top_k, num_samples=samples)
    weights = pd.Series({columns[i]: w for i, w in exp.as_map()[1]})
    return pd.DataFrame(exp.as_list(), columns=["condition", "weight"]), weights, float(exp.score)


def readable(value):
    return f"{value:,.4f}" if isinstance(value, (float, np.floating)) else str(value)


def reasons(values, X, top=3):
    out = []
    for idx, row in values.iterrows():
        top_features = row.abs().sort_values(ascending=False).index[:top]
        out.append("; ".join(f"{f}={readable(X.at[idx, f])} ({row[f]:+.6f})" for f in top_features))
    return pd.Series(out, index=values.index)


def score(raw, model, explain="flagged"):
    missing = sorted(set(FEED_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    prepared = prepare_features(raw)
    unreadable = prepared["Transaction_Date"].isna() | prepared["Transaction_Hour"].isna()
    result = pd.DataFrame({"transaction_id": prepared[ID_COL], "fraud_score": np.nan, "predicted_class": pd.NA,
                           "fraud_status": "Not scored", "triggered_rules": None, "top_reasons": None,
                           "error": np.where(unreadable, "date or time not readable", None)}, index=prepared.index)
    good = prepared[~unreadable]
    try:
        proba = model.pipe.predict_proba(good[model.features])[:, 1] if len(good) else []
    except ValueError as exc:
        if "NaN" not in str(exc):
            raise
        missing = good[model.features].isna()
        result.loc[missing.index[missing.any(axis=1)], "error"] = missing[missing.any(axis=1)].apply(
            lambda r: "missing value: " + ", ".join(r.index[r]), axis=1)
        good = good[~missing.any(axis=1)]
        proba = model.pipe.predict_proba(good[model.features])[:, 1] if len(good) else []
    if good.empty:
        return result, prepared
    flags = apply_rules(good, model.rules)
    result.loc[good.index, "fraud_score"] = proba.round(6)
    result.loc[good.index, "predicted_class"] = (proba >= model.threshold).astype(int)
    result.loc[good.index, "fraud_status"] = np.select([proba >= model.threshold, proba >= model.warning_threshold],
                                                       ["Fraud", "Warning"], "No")
    result.loc[good.index, "triggered_rules"] = flags.apply(lambda r: ", ".join(r.index[r]) or "None", axis=1)
    to_explain = good if explain == "all" else good[proba >= model.warning_threshold] if explain == "flagged" else good.iloc[:0]
    if len(to_explain):
        values, _ = shap_values(model, to_explain)
        result.loc[to_explain.index, "top_reasons"] = reasons(values, to_explain)
    return result, prepared


def save_scores(result, model, source, received_at=None, run_id=None, scored_at=None, audit=None):
    rows = result.assign(model_version=model.version, mode=model.mode, source=source, run_id=run_id,
                         received_at=received_at, audit_sample=False if audit is None else audit,
                         scored_at=scored_at or pd.Timestamp.now(tz="UTC"))
    rows["predicted_class"] = pd.to_numeric(rows["predicted_class"], errors="coerce")
    rows.to_sql("scores", get_engine(), schema="fraud_detection", if_exists="append", index=False, method="multi",
                chunksize=1000)


def run_job(now=None):
    now = now or pd.Timestamp.now(tz="UTC")
    model = load_model()
    with get_engine().begin() as conn:
        run_id = conn.execute(text("""
            INSERT INTO fraud_detection.job_runs (model_version, started_at, status)
            VALUES (:v, :t, 'running') RETURNING run_id
        """), {"v": model.version, "t": now}).scalar()
    try:
        raw = read_sql("""
            SELECT t.* FROM fraud_detection.transactions t
            WHERE t.received_at <= :now AND NOT EXISTS (
                SELECT 1 FROM fraud_detection.scores s WHERE s.transaction_id = t."Transaction_ID" AND s.source = 'job')
            ORDER BY t.received_at
        """, now=now)
        raw = raw.drop_duplicates(ID_COL)
        result, _ = score(raw, model) if len(raw) else (pd.DataFrame(), None)
        if len(result):
            rng = np.random.default_rng(run_id)
            audit = (result["fraud_status"] == "No") & (rng.random(len(result)) < AUDIT_SHARE)
            save_scores(result, model, "job", pd.to_datetime(raw["received_at"], utc=True).array, run_id, now, audit.values)
        failed = int((result["fraud_status"] == "Not scored").sum()) if len(result) else 0
        status = "ok" if failed == 0 else "failed" if failed == len(result) else "partial"
        message = None if failed == 0 else "; ".join(f"{n:,} not scored ({e})" for e, n in
                                                     result["error"].str.split(":").str[0].value_counts().items())
    except Exception as exc:
        raw, result, failed, status, message = pd.DataFrame(), pd.DataFrame(), 0, "failed", str(exc)[:500]
    execute("""
        UPDATE fraud_detection.job_runs SET finished_at = :t, rows_read = :r, rows_scored = :s, rows_failed = :f,
               status = :st, message = :m WHERE run_id = :id
    """, t=now, r=len(raw), s=len(result) - failed, f=failed, st=status, m=message, id=run_id)
    return {"run_id": run_id, "rows": len(raw), "failed": failed, "status": status}


def deploy(row, model_features):
    model_row = {"model_name": row["model_name"], "algorithm": row["algorithm"], "balancing": row["balancing"],
                 "artifact": bytes(row["artifact"]), "sha256": row["sha256"],
                 "size_kb": round(len(bytes(row["artifact"])) / 1024, 1), "threshold": row["threshold"],
                 "warning_threshold": row["warning_threshold"], "passed_quality_gate": bool(row["passed_quality_gate"]),
                 "trained_on_rows": row["trained_on_rows"],
                 **{c: json.dumps(row[c]) for c in ("features", "rule_settings", "metrics", "library_versions")}}
    feature_rows = [{**{k: f.get(k) for k in ("feature", "importance_rank", "is_categorical", "shap_importance",
                                              "permutation_importance", "effect")},
                     "stats": json.dumps(f.get("stats")), "model_name": row["model_name"]} for f in model_features]
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM fraud_detection.model WHERE model_name = :model_name"), model_row)
        conn.execute(text("""
            INSERT INTO fraud_detection.model
                (model_name, algorithm, balancing, artifact, sha256, size_kb, features, threshold, warning_threshold,
                 rule_settings, metrics, passed_quality_gate, library_versions, trained_on_rows)
            VALUES (:model_name, :algorithm, :balancing, :artifact, :sha256, :size_kb, CAST(:features AS JSONB), :threshold,
                    :warning_threshold, CAST(:rule_settings AS JSONB), CAST(:metrics AS JSONB), :passed_quality_gate,
                    CAST(:library_versions AS JSONB), :trained_on_rows)
        """), model_row)
        if feature_rows:
            conn.execute(text("""
                INSERT INTO fraud_detection.model_features
                    (model_name, feature, importance_rank, is_categorical, shap_importance, permutation_importance, effect, stats)
                VALUES (:model_name, :feature, :importance_rank, :is_categorical, :shap_importance, :permutation_importance,
                        :effect, CAST(:stats AS JSONB))
            """), feature_rows)


def deployment(version):
    return read_sql("SELECT * FROM fraud_detection.deployments WHERE version = :v", v=version).iloc[0].to_dict()


def activate_version(version):
    row = deployment(version)
    deploy(row, row["model_features"])


def set_mode(version, mode):
    execute("UPDATE fraud_detection.deployments SET mode = :m WHERE version = :v", m=mode, v=version)


if __name__ == "__main__":
    run = run_job()
    print(run)
    import monitoring
    try:
        print(f"alert sent: {bool(monitoring.hourly_alert(run['run_id']))}")
    except Exception as exc:
        print(f"alert not sent: {exc}")
