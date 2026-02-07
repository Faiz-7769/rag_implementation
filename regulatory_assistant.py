import os
import sys
import json
import re
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

current_dir = os.path.dirname(os.path.abspath(__file__))
VECTOR_DB_PATH = os.path.join(current_dir, "vectordb")


def load_resources():
    print("--- 1. Loading Resources ---")

    if not os.path.exists(VECTOR_DB_PATH):
        print(f" Vector DB not found at {VECTOR_DB_PATH}")
        sys.exit(1)

    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    db = FAISS.load_local(
        VECTOR_DB_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )

    print("Vector DB loaded.")

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0,
        max_tokens=1024
    )

    return db, llm


def run_rag_pipeline(db, llm, query: str):
    print("--- 2. Retrieving Context & Generating ---")

    docs = db.similarity_search(query, k=5)

    context_text = "\n\n".join([
        f"{d.page_content}\n(Source: {d.metadata.get('source')} Page {d.metadata.get('page')})"
        for d in docs
    ])

    prompt = ChatPromptTemplate.from_template("""
You are a regulatory reporting assistant for UK COREP reporting.

Use the regulatory context to map the scenario into COREP Own Funds template.
Do not invent financial values. Use only numbers from the scenario.

RULES:
- CET1 → COMMON EQUITY TIER 1
- Tier2 → TIER 2
- AT1 is different from Tier2
- If missing, use "Not provided"

Return ONLY valid JSON in this format:

{{
  "template": "Own Funds",
  "fields": [
    {{
      "name": "",
      "value": "",
      "justification": ""
    }}
  ]
}}

CONTEXT:
{context}

SCENARIO:
{question}
""")

    chain = prompt | llm

    print("⏳ Querying LLM...")
    response = chain.invoke({
        "context": context_text,
        "question": query
    })

    raw = response.content.strip()

    match = re.search(r'\{[\s\S]*\}', raw)
    if not match:
        raise ValueError("No JSON found in model output:\n" + raw)

    data = json.loads(match.group(0))
    return data, docs


def display_report(data, docs):
    template_name = data.get("template", "COREP Template")
    fields = data.get("fields", [])

    print("\n" + "="*60)
    print(f"{template_name.upper()} – HUMAN READABLE REPORT")
    print("="*60)

    name_w = max([len(f.get("name","")) for f in fields] + [20])
    val_w  = max([len(str(f.get("value",""))) for f in fields] + [10])

    print(f"{'Field'.ljust(name_w)} | {'Value'.ljust(val_w)}")
    print("-"*(name_w + 3 + val_w))

    for f in fields:
        print(f"{f['name'].ljust(name_w)} | {str(f['value']).ljust(val_w)}")

    
    print("\n Justifications:")
    for f in fields:
        print(f"• {f['name']}: {f['justification']}")


    print("\n  Audit Log:")
    seen = set()
    for d in docs:
        src = d.metadata.get("source")
        pg = d.metadata.get("page")
        if (src, pg) not in seen:
            print(f"- {src}, Page {pg}")
            seen.add((src, pg))


    print("\n Validation Check:")

    required_fields = [
        "COMMON EQUITY TIER 1",
        "TIER 2",
        "ADDITIONAL TIER 1",
        "CONSOLIDATED OWN FUNDS"
    ]

    present_fields = {
        f["name"].upper().strip(): str(f["value"]).strip()
        for f in fields
    }

    for req in required_fields:
        found = False

        for name, value in present_fields.items():
            if req in name:
                found = True
                if value.lower() in ["not provided", "", "0"]:
                    print(f"⚠ Field present but value missing: {req}")
                break

        if not found:
            print(f" Missing required COREP field: {req}")

    print(" Validation completed.")



if __name__ == "__main__":
    vector_db, groq_llm = load_resources()

    user_query = """
    Bank reporting scenario:
    CET1 capital = 10 million
    Tier2 capital = 3 million

    How should this be reported in COREP Own Funds template?
    """

    try:
        report_data, source_docs = run_rag_pipeline(vector_db, groq_llm, user_query)
        display_report(report_data, source_docs)

    except Exception as e:
        print(f"\n Pipeline Error: {e}")
