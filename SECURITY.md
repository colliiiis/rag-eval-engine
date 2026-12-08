# Security Policy — ClickHouse Production RAG Engine

## Supported Versions

| Version | Supported |
| :--- | :---: |
| main (latest) | Yes |

## Security & Threat Model

This service is hardened against adversarial LLM and infrastructure attack vectors (see [SECURITY.md](SECURITY.md)):

| Attack Vector | Mitigation Control | Module |
| :--- | :--- | :--- |
| Indirect Prompt Injection | Context & user query wrapped in strict XML tags (<retrieved_context>, <untrusted_user_question>) with system override rules | src/generation/generator.py |
| Unicode Homoglyph & Zero-Width Smuggling | NFKC normalization and control-character stripping on all incoming queries | src/api/schemas.py |
| Hallucination / Out-of-Domain Abuse | Grounded generation with inline [doc_id] citations + O(1) cosine drift alerting | src/monitoring/tracker.py |
| Payload & Token Exhaustion (DoS) | Strict Pydantic length bounds (max_length=1000, top_k <= 10) | src/api/schemas.py |

## Reporting a Vulnerability

Please report suspected security vulnerabilities via GitHub Security Advisories or private issue disclosure before public release.