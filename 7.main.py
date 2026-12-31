"""
main.py - controls the evaluation flow across Google Gemini and Amazon Bedrock.

For each model:
  1. load the model through its provider (Google Gemini or Amazon Bedrock)
  2. run the golden dataset (generate SQL for each question)
  3. run the generated SQL on the DB (get a result)
  4. evaluate (compare to gold, using evaluator.py)
  5. log the score

Files it depends on:
  - schema.sql             (the schema, for the prompt)
  - golden_hard.csv       (questions + gold_sql + order_sensitive)
  - model_bedrock_slug.py  (the 5 Bedrock models under test)
  - 6.evaluator.py         (the comparison logic)

Setup:
  pip install -r requirements.txt
  .env file with GOOGLE_API_KEY, AWS_PROFILE, and AWS_DEFAULT_REGION
"""
import os
import re
import json
import sqlite3
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from model_bedrock_slug import MODELS as BEDROCK_MODELS

_evaluator_path = Path(__file__).with_name("6.evaluator.py")
_evaluator_spec = spec_from_file_location("evaluator", _evaluator_path)
if _evaluator_spec is None or _evaluator_spec.loader is None:
    raise ImportError(f"Cannot load evaluator module from {_evaluator_path}")
_evaluator_module = module_from_spec(_evaluator_spec)
_evaluator_spec.loader.exec_module(_evaluator_module)
evaluate_one = _evaluator_module.evaluate_one

# ---------- CONFIG ----------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION")

MODELS = [
    ("Gemini 3.8 Flash", "google", "gemini-3.8-flash"),
] + [(name, "bedrock", model_id) for name, model_id in BEDROCK_MODELS]

DB_PATH = "ipl_2021_2024.db"
SCHEMA_PATH = "schema.sql"
GOLDEN_PATH = "golden_hard.csv"
RESULTS_PATH = "eval_results.csv"
# ----------------------------


# ---------- helpers ----------
def load_schema():
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        return f.read().strip()


def load_golden():
    return pd.read_csv(GOLDEN_PATH)


def make_llm(provider, model_id):
    """Create a model client for Google Gemini or Amazon Bedrock."""
    if provider == "google":
        return ChatGoogleGenerativeAI(
            model=model_id,
            google_api_key=GOOGLE_API_KEY,
            max_output_tokens=800,
        )
    if provider == "bedrock":
        return ChatBedrockConverse(
            model=model_id,
            region_name=AWS_REGION,
            temperature=0,
            max_tokens=800,
        )
    raise ValueError(f"Unsupported model provider: {provider}")


def clean_sql(raw):
    """Strip markdown fences / prose, return runnable SQL."""
    if not raw:
        return ""
    if isinstance(raw, list):
        text_blocks = [
            block["text"]
            for block in raw
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        if not text_blocks:
            raise TypeError("Model response contained no text blocks")
        raw = "\n".join(text_blocks)
    if not isinstance(raw, str):
        raise TypeError(f"Expected model response text, got {type(raw).__name__}")
    text = raw.strip()
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    text = re.sub(r"^\s*sql\s*\n", "", text, flags=re.IGNORECASE)
    m = re.search(r"\b(SELECT|WITH)\b", text, re.IGNORECASE)
    if m:
        text = text[m.start():]
    return text.strip().strip("`").rstrip(";").strip("`").strip()


def generate_sql(question, schema, llm):
    """Ask one model for SQL and return the cleaned query."""
    system_msg = (
        "You are a text-to-SQL generator. Given a database schema and a question, "
        "return a single SQL query that answers it. Use SQLite syntax. "
        "Return only the SQL query."
    )
    user_msg = f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"

    response = llm.invoke([
        SystemMessage(content=system_msg),
        HumanMessage(content=user_msg),
    ])

    raw = response.content
    cleaned = clean_sql(raw)
    if not cleaned:
        print(f"  RAW (uncleaned): {repr(raw)[:300]}")

    return cleaned


def run_sql(conn, sql):
    """Run SQL on the DB. Returns a DataFrame, or None if it errored."""
    try:
        return pd.read_sql_query(sql, conn)
    except Exception:
        return None


def gold_result_to_df(gold_result_json):
    """Rebuild the gold result DataFrame from the stored JSON."""
    obj = json.loads(gold_result_json)
    return pd.DataFrame(obj["rows"], columns=obj["columns"])


# ---------- the main flow ----------
def run_eval():
    schema = load_schema()
    golden = load_golden()
    conn = sqlite3.connect(DB_PATH)

    all_rows = []
    scoreboard = {}

    for name, provider, model_id in MODELS:
        print(f"\n{name}")
        llm = make_llm(provider, model_id)
        correct = 0
        quota_exhausted = False

        for _, g in golden.iterrows():
            qid = g["id"]
            question = g["question"]
            order_sensitive = str(g["order_sensitive"]).upper() == "TRUE"
            gold_df = gold_result_to_df(g["gold_result_json"])

            # 2. generate SQL
            if quota_exhausted:
                sql = ""
                reason = "quota_exhausted"
                generated_df = None
            else:
                try:
                    sql = generate_sql(question, schema, llm)
                except Exception as e:
                    error = str(e).upper()
                    quota_exhausted = (
                        "RESOURCE_EXHAUSTED" in error or "QUOTA" in error
                    )
                    reason = "quota_exhausted" if quota_exhausted else "gen_error"
                    print(f"  #{qid:2} [{g['difficulty']:6}] XX  {reason}")
                    all_rows.append(dict(model=name, id=qid, difficulty=g["difficulty"],
                                         correct=False, reason=reason, sql=""))
                    continue

                # 3. run on DB
                generated_df = run_sql(conn, sql)

                # 4. evaluate
                verdict = evaluate_one(gold_df, generated_df, order_sensitive)
                if verdict["correct"]:
                    correct += 1
                reason = verdict["reason"]

            if quota_exhausted and not sql:
                all_rows.append(dict(model=name, id=qid, difficulty=g["difficulty"],
                                     correct=False, reason=reason, sql=""))
                print(f"  #{qid:2} [{g['difficulty']:6}] XX  {reason}")
                continue

            mark = "OK " if reason == "match" else "XX "
            print(f"  #{qid:2} [{g['difficulty']:6}] {mark} {reason}")
            all_rows.append(dict(model=name, id=qid, difficulty=g["difficulty"],
                                 correct=reason == "match", reason=reason, sql=sql))

        total = len(golden)
        scoreboard[name] = correct

    conn.close()

    # 5. print final scores and save detailed CSV
    print("\nFINAL SCOREBOARD")
    total = len(golden)
    for name, _, _ in MODELS:
        c = scoreboard[name]
        print(f"  {name:18s} {c:2}/{total}  = {100*c/total:5.1f}%")

    pd.DataFrame(all_rows).to_csv(RESULTS_PATH, index=False)


if __name__ == "__main__":
    if not GOOGLE_API_KEY:
        raise SystemExit("Missing GOOGLE_API_KEY - add it to your .env file")
    if not AWS_REGION:
        raise SystemExit("Missing AWS_DEFAULT_REGION - add it to your .env file")
    run_eval()