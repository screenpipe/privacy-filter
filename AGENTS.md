# AGENTS.md — screenpipe/privacy-filter

Production CPU-only PII inference service running inside a Tinfoil confidential-compute enclave (`POST /filter` for text, `POST /image/detect` for images).

## Single Sources of Truth

- **Upstream model lineage, eval receipts & SHA-256 manifest:** `screenpipe/screenpipe-pii-bench` (`models/release-manifest.json`)
- **GCS model & dataset lake:** `gs://screenpipe-pii-lake/` (`models/text/`, `models/vision/`)
- **Desktop Rust runtime:** `screenpipe/screenpipe` (`crates/screenpipe-redact/`)
- **Public benchmark:** `screenpipe/screenleak`

## Critical Invariants

1. **Reproducible enclave measurements (pin every artifact).** Every model baked into `Dockerfile.cpu` (`build_download.py`, `ADD --checksum=sha256:...`) MUST use an immutable commit SHA and verified SHA-256 digest. Never fetch floating `main` URLs or unverified weights.
2. **Do not bump `cvm-version` in `tinfoil-config.yml` alongside app semver.** `cvm-version` tracks the Tinfoil guest OS on `iridium-1`; only update `containers[0].image` digest (`ghcr.io/screenpipe/privacy-filter:<semver>@sha256:...`) when releasing a new container build.
3. **Privacy-only attack surface.** Keep `PRIVACY_ONLY=true` and expose only `/health`, `/filter`, and `/image/detect` in `tinfoil-config.yml`. Do not re-introduce chat or generative model proxy routes.
4. **Zero OCR & zero raw text in `/image/detect`.** Vision redaction uses `rfdetr_v130a` (whole-frame + 4-tile NMS) plus optional zero-text `pii_role_fusion_v4`. Strip any raw text fields from incoming `ax_nodes` on ingress before fusion, and never add OCR dependencies to `Dockerfile.cpu`.
5. **Keep training code and benchmark scripts out of this repo.** All training scripts, datasets, and benchmarks belong in `screenpipe/screenpipe-pii-bench`. Whenever you promote a new text or vision checkpoint here, update `screenpipe-pii-bench/models/release-manifest.json` in lockstep.
6. **File header convention.** Add the standard screenpipe 3-line header to any source file you create or edit.

## Pre-Release Verification

Before opening a PR or triggering the `privacy-filter release` GHCR workflow:
```bash
cargo test --locked
```
When changing `Dockerfile.cpu` or pinned weights, verify `/app/privacy-filter --smoke` passes inside the built image and confirm the pinned SHA-256s match `screenpipe-pii-bench/models/release-manifest.json` and `crates/screenpipe-redact/`. (Legacy GPU `Dockerfile` retains `server.py` and its Python unittest suite.)
