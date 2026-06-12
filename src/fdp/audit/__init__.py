"""
Audit / chain-of-custody (§11, CLAUDE.md invariant #8).

Write side lives in the job store (every append_audit is hash-chained at
write time); this package is the read/verify side plus the PHI-safe access
logging helper.
"""

from fdp.audit.access import log_access
from fdp.audit.chain import ChainVerification, verify_chain

__all__ = ["ChainVerification", "log_access", "verify_chain"]
