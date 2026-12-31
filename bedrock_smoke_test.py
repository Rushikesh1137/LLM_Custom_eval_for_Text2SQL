"""Generate and execute one test query with each configured Bedrock model."""

import os
import sqlite3
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from model_bedrock_slug import MODELS


load_dotenv()

_runner_path = Path(__file__).with_name("7.main.py")
_runner_spec = spec_from_file_location("evaluation_runner", _runner_path)
if _runner_spec is None or _runner_spec.loader is None:
    raise ImportError(f"Cannot load evaluation runner from {_runner_path}")
_runner = module_from_spec(_runner_spec)
_runner_spec.loader.exec_module(_runner)

QUESTION = "How many matches are in the database?"


def main():
    if not os.getenv("AWS_DEFAULT_REGION"):
        raise SystemExit("Missing AWS_DEFAULT_REGION - add it to your .env file")

    schema = _runner.load_schema()
    database_path = Path(_runner.DB_PATH).resolve()
    conn = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")

    try:
        for name, model_id in MODELS:
            print(f"\n{'=' * 60}\nMODEL: {name} ({model_id})")
            try:
                llm = _runner.make_llm("bedrock", model_id)
                sql = _runner.generate_sql(QUESTION, schema, llm)
            except Exception as exc:
                print(f"Invocation: FAILED - {type(exc).__name__}: {exc}")
                continue

            if not sql:
                print("Invocation: returned no SQL")
                continue

            print("Invocation: OK")
            print("Generated SQL:")
            print(sql)

            try:
                result = pd.read_sql_query(sql, conn)
            except Exception as exc:
                print(f"Database execution: FAILED - {type(exc).__name__}: {exc}")
                continue

            print("Database execution: OK")
            print(result.to_string(index=False) if not result.empty else "(no rows)")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
