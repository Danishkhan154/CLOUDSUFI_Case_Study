import os
from typing import List, Dict
import requests


DEFAULT_GROQ_MODEL = "mixtral-8x7b-32768"


def build_prompt(query: str, context_chunks: List[Dict], asset_id: str | None = None) -> str:
    context_sections = []

    for chunk in context_chunks:
        context_sections.append(
            f"Document: {chunk['source']}, Page: {chunk['page']}\n{chunk['text']}"
        )

    context_text = "\n\n---\n\n".join(context_sections)
    asset_section = f"Asset: {asset_id}\n\n" if asset_id else ""

    return f"""
You are a helpful AI assistant.

Answer the user's question ONLY using the context provided below.

{asset_section}Context:
{context_text}

Question:
{query}

Instructions:
- Use only the given context
- Be concise and clear
- Include citations like (Document: file.pdf, Page: 3)
- If answer is not in context, say: "Not found in provided documents"

Answer:
"""


def call_groq_api(prompt: str, api_key: str, model: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You answer questions strictly from provided context and include citations.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": 0.2,
        "max_tokens": 512,
    }

    response = requests.post(url, headers=headers, json=payload, timeout=30)

    # Debug (very useful if something breaks again)
    if response.status_code != 200:
        raise Exception(f"GROQ API Error: {response.status_code} - {response.text}")

    data = response.json()

    return data["choices"][0]["message"]["content"].strip()


def generate_answer(
    query: str,
    relevant_chunks: List[Dict],
    api_key: str,
    model: str = DEFAULT_GROQ_MODEL,
    asset_id: str | None = None,
) -> str:
    if not relevant_chunks:
        return "No relevant content found in uploaded documents."

    if not api_key:
        raise ValueError("GROQ API key is missing")

    prompt = build_prompt(query, relevant_chunks, asset_id=asset_id)

    return call_groq_api(prompt, api_key=api_key, model=model)