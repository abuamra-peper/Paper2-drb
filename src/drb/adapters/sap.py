"""SAP Cloud Infrastructure Dataset adapter.

The archive layout and column names are not documented on the Zenodo page or in the paper (checked
2026-11-29). The paper names the per-VM metrics `vrops_virtualmachine_cpu_usage_ratio` and
`vrops_virtualmachine_memory_consumed_ratio` (percent of the requested resources) and states that
the data start on 2024-07-31 00:00 UTC, span 30 days and are sampled every 30-300 s.

This adapter is completed after `scripts/02_audit_schema.py sap` has produced
`reports/schema_audit_sap.md`. It must return the same structure as the other adapters:
    meta: DataFrame with vm_id, group (project/tenant hash, else vm_id), vcpu, mem_gb, owner_resized
    arrays: {"cpu": [n, T] fraction of allocation, "mem": [n, T] fraction of allocation} on a 300 s grid
    info: dict (dataset, start time, step_seconds, source file names and hashes)
"""
from __future__ import annotations

from pathlib import Path


def build(raw_dir: Path):
    raise NotImplementedError(
        "SAP adapter not implemented yet: run `python scripts/02_audit_schema.py sap` and share "
        "reports/schema_audit_sap.md so the column mapping can be written from the real file layout.")
