# Working on privacy-filter

- Keep `PRIVACY_ONLY=true`. The Tinfoil shim exposes only `/health`, `/filter` and `/image/detect`. Do not add chat or model proxies.
- Keep image detection OCR-free. Discard raw accessibility text on ingress before role fusion.
- Pin model downloads in `Dockerfile.cpu` to immutable revisions or versioned release assets and verify SHA-256 digests. Nitro reuses this block.
- Keep training, datasets and benchmarks in `screenpipe/screenpipe-pii-bench`. Update its `models/release-manifest.json` with each checkpoint promotion and check hashes against `screenpipe/screenpipe/crates/screenpipe-redact/`.
- For container releases, change the image reference in `tinfoil-config.yml`. The guest OS has its own `cvm-version`.
- Preserve the standard three-line source header. Run `cargo test --locked` before a PR or release. For CPU image or weight changes, also verify `/app/privacy-filter --smoke` inside the built image.
