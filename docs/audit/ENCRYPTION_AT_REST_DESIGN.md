# Blob Encryption at Rest — Design (invariant #8 gap)

**Status:** design only — deliberately NOT implemented in the 2026-07 stabilization
session (crypto under time pressure is how you get worse-than-nothing crypto).
This document scopes the work; a startup warning (see §6) makes the gap loud in
the meantime.

**The gap (audit §13/§18.8):** CLAUDE.md invariant #8 says "encrypt blobs at
rest"; nothing in the code does. `store/blobs.py` delegates encryption entirely
to external configuration, and local deployments write plaintext PHI to disk.

## 1. What is stored where today (verified in `src/fdp/store/blobs.py`)

Two backends behind one `BlobStore` protocol (`put(key, bytes) -> uri`,
`get(uri) -> bytes`), selected by `FDP_BLOB_BACKEND` (`local` | `s3`,
default **local**):

| Backend | Mechanism | Encryption today |
|---|---|---|
| `LocalBlobStore` (`blobs.py:33-46`) | `Path.write_bytes` under `settings.blob_dir` (default `.fdp_blobs/`) | **None.** Plaintext files. On the dev box `.fdp_blobs/` holds thousands of unencrypted originals. |
| `S3BlobStore` (`blobs.py:49-73`) | boto3 `put_object` against `settings.s3_endpoint_url` (MinIO locally; R2/AWS in cloud) | **None in code.** No `ServerSideEncryption` parameter is sent; the docstring delegates to bucket-level config, which nothing provisions or verifies. |

What flows through the store (all PII/PHI-bearing):
- `jobs/{job_id}/original` — the uploaded document, verbatim.
- `jobs/{job_id}/extracted/page_N.{jpg,png}` — extracted scanned-PDF pages.
- `jobs/{job_id}/embedded/p{page}_obj{obj}.{ext}` — embedded-image handoffs.
- Detector masks (PNG) referenced by overlay/evidence endpoints.

Everything else (job records, audit chain) lives in the job store
(memory/Postgres), out of scope here.

## 2. Candidate approaches

### A. Application-level envelope encryption (encrypt in `BlobStore.put`, decrypt in `get`)
Every blob is encrypted with a fresh data-encryption key (DEK, AES-256-GCM);
the DEK is wrapped by a key-encryption key (KEK) and stored alongside the
ciphertext (header: KEK id + wrapped DEK + nonce). `get()` unwraps and decrypts.

- **Pros:** works identically for BOTH backends (closes the local-disk hole,
  which no S3-side option does); provider-independent; key rotation = re-wrap
  DEKs, not re-encrypt blobs; invariant #8 becomes enforced *in code*, testable.
- **Cons:** real crypto code to get right (nonce discipline, AAD binding the
  key/URI so blobs can't be swapped, KEK storage); CPU cost per put/get
  (AES-GCM is fast; negligible vs inference); adds a critical secret
  (`FDP_BLOB_KEK`) to ops; bugs here are catastrophic (data loss).
- The `cryptography` library (already a transitive dep via pikepdf) provides
  AESGCM; no new dependency.

### B. Rely on storage-side encryption per backend
- **S3/MinIO:** send `ServerSideEncryption` on every `put_object` (SSE-S3 or
  SSE-KMS), plus a startup `get_bucket_encryption` check that *verifies* the
  bucket default and refuses/warns if absent. MinIO supports SSE-S3 with KES;
  Cloudflare R2 encrypts at rest unconditionally.
- **Local disk:** there is no application hook — encryption is FileVault/LUKS
  full-disk encryption, i.e. an ops requirement, not code. The best code can do
  is detect nothing and warn (§6).
- **Pros:** ~20 lines; no key management in-app; provider-audited crypto.
- **Cons:** invariant #8 stays *un*enforced for the local backend (the default
  dev/test path and the actual current deployment); trust moves to deployment
  discipline; SSE header ≠ verified bucket policy (must check both).

### C. Hybrid (recommended) — B now, A for the local backend later
SSE headers + bucket verification for S3 (cheap, real), and either (i) declare
the local backend dev-only-behind-FDE with a loud warning, or (ii) implement
envelope encryption for `LocalBlobStore` only, where no storage-side option
exists.

## 3. Key management options for this stack

| Option | Fit |
|---|---|
| Env-var KEK (`FDP_BLOB_KEK`, 32-byte base64) | Matches existing secrets posture (`FDP_API_KEY`, `FDP_WEBHOOK_SECRET` are env-vars). Weakest custody but honest for docker-compose scale. Rotation: `FDP_BLOB_KEK_PREVIOUS` list for unwrap-only. |
| MinIO KES / AWS KMS (SSE-KMS) | Right answer for the S3 backend at production scale; keys never touch app code. |
| OS keychain / HSM | Overkill for v1; revisit if a compliance regime demands custody separation. |

## 4. Audit / chain-of-custody impact

- `put`/`get` events are already implicit in job lifecycle events; add
  `blob.encrypted` metadata (algorithm, KEK id) to the `job.created` audit
  payload so custody records state how the original was protected.
- Encrypted blobs must NOT break `GET /{id}/source` verbatim streaming
  (invariant #2): decrypt-then-stream returns the original bytes exactly;
  content hashes are computed pre-encryption (already the case — hash at
  upload, `documents.py:70`), so dedupe and the benchmark TAMPER check are
  unaffected.
- The audit hash chain itself is unaffected (it stores no blob bytes).

## 5. Migration for existing blobs

Header-sniff versioning: encrypted blobs start with a magic prefix
(`FDPE1\x00` + KEK id + wrapped DEK + nonce); `get()` reads legacy plaintext
blobs when the magic is absent. A one-shot `scripts/encrypt_blobs.py` walks
`blob_dir`/bucket, encrypts in place (write-new, fsync, atomic rename),
re-verifies SHA-256 of the decrypted output against the job record's
`content_hash` before deleting the plaintext. Idempotent (skips already-magic
blobs); dry-run mode first. Legacy-read support is removed one release after
migration completes.

## 6. Interim mitigation (shipped with this doc)

`get_blob_store()` logs a WARNING at startup when `LocalBlobStore` is selected:
plaintext PHI on disk, invariant #8 unenforced, rely on full-disk encryption
until this design lands. No behavior change.

## 7. Recommendation + effort

**Recommend C:** (1) S3: SSE header + bucket-encryption verification —
~0.5 day incl. tests against MinIO; (2) local: envelope encryption
(AES-256-GCM, env-var KEK, header-versioned) since no storage-side hook exists
— ~2 days incl. nonce/AAD tests, failure-mode tests (missing/wrong KEK →
explicit error, never silent plaintext), and the migration script (~1 day,
run + verify). Total ≈ 3.5 focused days, its own session, with review of the
crypto code path before merge. Until then the §6 warning keeps the gap loud.
