# Security

Hive runs code on volunteers' computers and keeps a credit ledger, so we take reports seriously and are grateful for them.

## How to report

Please report privately, not in a public issue:

- Use GitHub's private vulnerability reporting: https://github.com/straubventures/hive/security/advisories/new
- If that isn't available to you, open an issue asking for a private contact, without any details of the problem.

Helpful to include: what you found, steps to reproduce it, what an attacker could do with it, and the version or commit (for the app, `~/.hive/installed_sha`). We'll acknowledge your report, keep you posted while we fix it, and credit you when it's public if you'd like.

Please give us reasonable time to fix a problem before sharing it. Test against your own computers and a local server (`./dev.sh`). Don't run attacks against https://thehivenet.web.app that affect other members, slow the service down, or touch other people's data or credits.

## In scope

- The worker app (`worker/`, the `hivenet` package on PyPI, the MCP server): anything that lets the network, a recipe, a dataset, a model file or an update run code on a member's computer, escape the trainer's sandbox, read the member's files, or install an unsigned update.
- The installers (`install.sh`, `install.ps1`) and the source download they verify.
- The server (`server/`): forging or replaying signed requests, acting as another member, creating or spending credits you didn't earn, getting paid for fake or harmful training work, bypassing review or screening, admin sign-in and permissions.
- The browser worker (`/contribute.html`) and the website: cross-site scripting, key theft, anything that reveals an IP address or identifies a member.
- The shared code in `core/` (signing, recipes, loading weights).

## Out of scope

- Denial of service by sheer volume against the hosted site.
- Findings that need an already-compromised computer (for example, reading `~/.hive/identity.key` as the same user). Keeping that file private is like keeping a password file private.
- A volunteer tampering with their own copy of the worker, as long as the server's checks still keep the network honest. Verification is meant to make cheating pointless, not impossible.
- Limits we already describe openly, such as the Windows trainer having no sandbox yet (https://thehivenet.web.app/safety.html).
- Missing best-practice headers without a concrete attack.

## How Hive is built to be safe

Training tasks bring data, never code. Weights travel only as safetensors, checked against hashes the server signed. Every recipe is signed by a server key pinned in the worker. Member requests carry hybrid post-quantum signatures (ML-DSA-65 + Ed25519) covering the time, path and body. The full list: https://thehivenet.web.app/safety.html
