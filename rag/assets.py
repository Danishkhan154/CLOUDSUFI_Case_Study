import difflib
import os
import re
from typing import Dict, List, Optional

AssetSchema = Dict[str, object]

# Canonical asset definitions. Each asset may have multiple source name variants
# and can optionally include an asset_type for additional classification.
CANONICAL_ASSETS: List[AssetSchema] = [
    {
        "asset_id": "invoice",
        "normalized_name": "invoice",
        "source_names": ["inv", "bill", "billing statement", "receipt"],
        "asset_type": "financial",
    },
    {
        "asset_id": "contract",
        "normalized_name": "contract",
        "source_names": ["agreement", "contract agreement", "service contract"],
        "asset_type": "legal",
    },
    {
        "asset_id": "report",
        "normalized_name": "report",
        "source_names": ["analysis", "research report", "summary report"],
        "asset_type": "business",
    },
    {
        "asset_id": "purchase_order",
        "normalized_name": "purchase order",
        "source_names": ["po", "order form", "purchase order form"],
        "asset_type": "procurement",
    },
    {
        "asset_id": "policy",
        "normalized_name": "policy",
        "source_names": ["policy document", "corporate policy", "guideline"],
        "asset_type": "governance",
    },
]

UNKNOWN_ASSET_ID = "unknown_asset"

# Build flattened lookup structures for fast rule-based matching.
_asset_variant_to_id: Dict[str, str] = {}
_asset_variant_to_normalized: Dict[str, str] = {}
for asset in CANONICAL_ASSETS:
    canonical = asset["normalized_name"].lower()
    _asset_variant_to_id[canonical] = asset["asset_id"]
    _asset_variant_to_normalized[canonical] = canonical
    for name in asset["source_names"]:
        normalized = name.lower()
        _asset_variant_to_id[normalized] = asset["asset_id"]
        _asset_variant_to_normalized[normalized] = canonical


def _normalize_term(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def normalize_asset_name(name: str) -> str:
    """Normalize an asset name into its canonical normalized form."""
    normalized = _normalize_term(name)
    if normalized in _asset_variant_to_normalized:
        return _asset_variant_to_normalized[normalized]

    close_matches = difflib.get_close_matches(
        normalized,
        list(_asset_variant_to_normalized.keys()),
        n=1,
        cutoff=0.75,
    )
    if close_matches:
        return _asset_variant_to_normalized[close_matches[0]]

    return normalized


def map_asset_name_to_id(name: str) -> str:
    """Map any asset name variant to the canonical asset_id."""
    normalized = normalize_asset_name(name)
    return _asset_variant_to_id.get(normalized, UNKNOWN_ASSET_ID)


def extract_asset_from_query(query: str) -> Optional[str]:
    """Detect asset references in a user query using rule-based and fuzzy matching."""
    query_text = _normalize_term(query)
    if not query_text:
        return None

    words = query_text.split()
    for window in range(min(4, len(words)), 0, -1):
        for start in range(len(words) - window + 1):
            candidate = " ".join(words[start : start + window])
            if candidate in _asset_variant_to_id:
                return _asset_variant_to_id[candidate]

    close_matches = difflib.get_close_matches(
        query_text,
        list(_asset_variant_to_id.keys()),
        n=1,
        cutoff=0.72,
    )
    if close_matches:
        return _asset_variant_to_id[close_matches[0]]

    return None


def get_asset_id_for_source(source_name: str) -> str:
    """Resolve a document source name to its canonical asset_id."""
    base_name, _ = os.path.splitext(source_name)
    candidate = _normalize_term(base_name)
    if candidate in _asset_variant_to_id:
        return _asset_variant_to_id[candidate]
    return map_asset_name_to_id(source_name)


# Architecture note:
# In a production asset intelligence pipeline, documents would be stored in S3,
# metadata and asset tags would be extracted by Lambda or a batch ETL job,
# and the indexed vectors would live in a managed vector store such as OpenSearch.
# The final answer generation layer would be powered by Bedrock or another hosted LLM.
# This module encapsulates the local canonical asset layer for the current proof-of-concept.
