# LLM-Assisted PRA COREP Reporting Assistant (Prototype)

## Overview
This prototype demonstrates an LLM-assisted regulatory reporting tool focused on the COREP Own Funds template.  
It retrieves relevant regulatory guidance from PRA Rulebook and COREP instruction documents using a RAG pipeline, generates structured outputs aligned to reporting fields, maps them into a human-readable template, flags missing values, and provides an audit trail of regulatory sources used.

## Data Sources (Official Regulatory Documents)
The RAG knowledge base was created using publicly available PRA/Bank of England documents:

- PRA Policy Statement – Own Funds & Capital Instruments:
  https://www.bankofengland.co.uk/-/media/boe/files/prudential-regulation/policy-statement/2025/july/ps1225app2.pdf

- COREP Own Funds Reporting Instructions (Annex II):
  https://www.bankofengland.co.uk/-/media/boe/files/prudential-regulation/regulatory-reporting/banking/corep-own-funds-instructions.pdf

These documents were used solely for building the retrieval layer of the prototype.

## Features
- Retrieval-Augmented Generation (RAG) over PRA/COREP regulatory text
- Structured JSON output aligned to COREP Own Funds fields
- Human-readable template rendering
- Basic validation for missing reporting fields
- Audit log showing source document pages used

## Setup Instructions

1) Create virtual environment using python==3.10
2) Install dependencies: pip install -r requirements.txt

3) Create .env file: GROQ_API_KEY=your_key_here

4) Run: python regulatory_assistant.py
