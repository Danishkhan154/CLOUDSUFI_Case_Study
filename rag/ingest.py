from io import BytesIO
from typing import List, Dict

import pdfplumber

from rag.assets import get_asset_id_for_source


def chunk_page_text(text: str, source: str, page_number: int, chunk_size: int = 450, overlap: int = 100) -> List[Dict]:
    words = text.split()
    chunks = []
    start = 0
    asset_id = get_asset_id_for_source(source)

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end]).strip()
        if chunk_text:
            chunks.append(
                {
                    "text": chunk_text,
                    "content": chunk_text,
                    "asset_id": asset_id,
                    "source": source,
                    "page": page_number,
                }
            )
        if end == len(words):
            break
        start = end - overlap

    return chunks


def extract_pdf_chunks(file_name: str, file_bytes: bytes) -> List[Dict]:
    chunks = []
    with pdfplumber.open(BytesIO(file_bytes)) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text()
            if not page_text:
                continue
            page_chunks = chunk_page_text(page_text, file_name, page_number)
            chunks.extend(page_chunks)

    return chunks


def ingest_documents(uploaded_files: List) -> List[Dict]:
    all_chunks = []
    for uploaded_file in uploaded_files:
        file_name = uploaded_file.name
        file_bytes = uploaded_file.read()
        if not file_bytes:
            continue
        document_chunks = extract_pdf_chunks(file_name, file_bytes)
        all_chunks.extend(document_chunks)
    return all_chunks
