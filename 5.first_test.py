"""
First test (ChatOpenRouter version): send ONE question to ONE model via
OpenRouter, print the raw SQL. No loop, no scoring, no cleaning.

Setup:
  pip install langchain-openrouter
  Then fill in API_KEY and MODEL below.
"""

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

# ---------- FILL THESE IN ----------
MODEL   = "gemini-3.8-flash"          # 
# -----------------------------------

# 1. Read the schema from disk
with open("schema.sql", encoding="utf-8") as f:
    schema = f.read().strip()

# 2. The one question we're testing
question = "Who scored the most runs in 2024?"

# 3. Build the prompt (schema + question)
system_msg = (
    "You are a text-to-SQL generator. "
    "Given a database schema and a question, return a single SQL query that answers it. "
    "Use SQLite syntax. Return only the SQL query."
)
user_msg = f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"

# 4. Connect via ChatOpenRouter
llm = ChatGoogleGenerativeAI(
    model=MODEL,
    temperature=0,
    max_tokens=300
)

# 5. Send it and print what comes back
messages = [
    SystemMessage(content=system_msg),
    HumanMessage(content=user_msg),
]
response = llm.invoke(messages)

content = response.content

if isinstance(content, list):
    raw_sql = "\n".join(
        block["text"]
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )
else:
    raw_sql = content

raw_sql = raw_sql.strip()
if raw_sql.startswith("```"):
    raw_sql = raw_sql.split("\n", 1)[1]
    if raw_sql.endswith("```"):
        raw_sql = raw_sql[:-3]
raw_sql = raw_sql.strip()

print(raw_sql)

print("=" * 60)
print("QUESTION:", question)
print("=" * 60)
print("RAW MODEL OUTPUT:")
print(raw_sql)
print("=" * 60)