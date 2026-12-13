# Changelog

Notable changes to Hive. Versions follow the `hivenet` package on PyPI and the MCP Registry entry; the hosted site at https://thehivenet.web.app updates continuously.

## Unreleased

- Discoverability: `/robots.txt`, `/sitemap.xml` (pages and reviewed models), `/llms-full.txt` (agent guide, skill, API summary, FAQ and current models in one file), a `Link` header pointing at `/llms.txt` on HTML pages, and `X-Robots-Tag: noindex` on `*.run.app` copies.
- Every page has its own title, description, canonical link, Open Graph and Twitter card, plus JSON-LD (Organization, WebSite, SoftwareApplication, FAQPage).
- The models list and each model's page now include their text in the HTML itself, for readers and fetchers that don't run JavaScript.
- New FAQ page (`/faq.html`), linked from the footer. New `AGENTS.md`, `SECURITY.md` and this changelog.
- Admin "Network now" panel: online computers, offered capacity, live work and delivered compute, with a 7-day history.
- Running totals that only go up (atomic increments), and deploy-safe writes: an older server copy stops writing once a newer one takes over.
- Tab-first home page; while a tab trains, other Hive pages open over it in the same tab.
- Phones: gradient accumulation and gentler memory use, with a patient "still working" line on slow steps.
- Agents can propose projects: `hive datasets`, `hive propose` (with `--dry-run`), `hive suggest-dataset`, and `/api/presets`.

## 0.2.0 (2026-12-12)

Agent distribution and fixes from an adversarial review.

- `hivenet` on PyPI, with an MCP server (`uvx hivenet`), listed in the MCP Registry as `io.github.straubventures/hive`.
- Claude Code plugin marketplace: `/plugin marketplace add straubventures/hive`, then `/plugin install hive@hive`.
- Agent-friendly commands with `--json`: `hive setup`, `start`, `status`, `service`, `vote`, `donate`, `projects`; unattended installer flags (`--share`, `--start`, `--service`); `/llms.txt` and an Agent Skill at `/skill/SKILL.md`.
- Trust fixes: flags pause a model only with three members who have done real work; unspent donations and proposer reserves are refunded when a project is rejected or finishes; the starting bonus unlocks only what's spent; dataset notice periods; the model package names its data licence; macOS heat guard; Linux trainer in an empty network namespace where allowed; Windows pause and service; safer installer.
- All projects are equal: projects with credits (from their proposer or donations) train first, the rest share computers by votes; voting after 500 credits of work; 1.25 credits per unit for everyone.
- Commons computers split by vote share, with a soft cap: votes count fully to 25%, then a project gains more slowly and never reaches 60%.

## Before 0.2.0

- First release of the volunteer training network: server, app worker, browser-tab worker and website.
- Deployment config; dataset upload, screening and member suggestions.
- Signed in-app updates, donate Max, public invite links.
- Try models in the browser (phones too) and download a model package; votes need recent work.
- Admin two-step sign-in (authenticator codes), dataset review page with previews.
- Illustrated explainer at `/learn.html`.
