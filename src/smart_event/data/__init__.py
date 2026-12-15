"""Data ingestion, canonical schema validation, adapters, and dataset generation."""

from smart_event.data.schema import CANONICAL_COLUMNS, validate_canonical_df

__all__ = ["CANONICAL_COLUMNS", "validate_canonical_df"]
