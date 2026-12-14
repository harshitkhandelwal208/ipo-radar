# Security policy

IPO Radar runs locally and can store observations and research records on the operator's machine. Treat local databases, caches, exports, logs and configuration as potentially sensitive. Do not attach them to public issues.

## Reporting a vulnerability

Do not report vulnerabilities in a public issue. Contact the repository maintainer through a private channel already established with the project and include a concise description, affected version or commit, impact, and safe reproduction steps. Do not include credentials or real user/provider data. If no private contact channel is available, ask publicly for a private reporting route without disclosing exploit details.

There is no published response-time or supported-version commitment yet. The project is pre-release; response and remediation are handled by maintainers as capacity allows.

## Safe handling

Use synthetic fixtures, temporary stores and mocked network responses when reproducing problems. Never commit secrets, personal filesystem paths, private data, provider payloads, unreviewed dependencies, or model artifacts. Keep live collection explicit and authorized. Report suspected exposure promptly through the private route so maintainers can assess revocation and cleanup.
