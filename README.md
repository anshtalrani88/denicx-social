# 📘 Brand Doc Research Agent

Builds a brand document with weighted multi-source research, perspective-aware queries, and batch runs.

## What it does
- Collects research for brand vision, audience demographics, services/products, competitors, trends, and news
- Uses weighted source allocation across Google (Serper), Exa, NewsAPI, Reddit, GDELT, and optional Instagram
- Adds perspective keywords to queries (e.g., investor, customer, regulator)
- Generates a structured brand doc (Markdown) with citations and a source index
- Supports batch runs with periodic scheduling (while the Streamlit app is open)

## Required API keys
- **Hugging Face Token** (LLM synthesis via Hugging Face Inference API)
- **Serper API Key** (Google search)
- **Exa API Key**
- **NewsAPI Key** (optional for news coverage)
- **Instagram API URL + Key** (optional; expects a custom endpoint that accepts `query` + `limit`)

Set these as environment variables or in the Streamlit sidebar:
```
HUGGINGFACE_API_TOKEN=...
HUGGINGFACE_MODEL=mistralai/Mistral-7B-Instruct-v0.2
SERPER_API_KEY=...
EXA_API_KEY=...
NEWSAPI_KEY=...
INSTAGRAM_API_URL=...
INSTAGRAM_API_KEY=...
```

## Install & run
```bash
pip install -r requirements.txt
streamlit run ai_brand_doc_research_agent.py
```

## Usage
1. Fill in brand inputs (vision, services/products, region, audience, demographics)
2. Add perspective keywords + weights
3. Adjust source weights and total result budget
4. Run a single brand doc, or paste a JSON list for batch runs

## Outputs
Generated files are saved in `outputs/` next to the app:
- `brandname_timestamp.md` (brand document)
- `brandname_timestamp.json` (full run payload including sources)
