# AI usage log (for the journal's AI-disclosure statement)

Every row records what an AI tool produced and how a human checked it. Springer Nature policy: AI may assist with human oversight, verification and disclosure; it may not replace scholarly judgement, and it cannot be an author.

| Date | Tool / version | Task | Affected artefacts | Generated content? | Human verification |
|---|---|---|---|---|---|
| 2026-11-28 | Claude (Anthropic), via claude.ai | Literature search support, protocol and pre-registration drafting | Paper2 project documents | Yes (drafts) | Author reviewed and approved decisions D1–D7 (decision log, 28 Nov) |
| 2026-11-29 | Claude (Anthropic), via claude.ai | Research code v0.1 (src/drb, scripts, tests) | This repository | Yes (code) | Author ran the unit tests (23/23, later 27/27) and the synthetic smoke run on his PC; author approved the design changes recorded in DECISIONS.md |
| 2026-11-29 to 2026-12-01 | Claude (Anthropic), via claude.ai | Data audits, Gate A analysis, population restriction proposal, protocol v1.0, OSF registration text | Reports, configs, OSF f4mwe | Yes (analysis code, text) | Author approved every scientific decision (SAP stop rule, Azure V1, option B, protocol v1.0, title); author submitted the OSF registration himself |
| 2026-12-01 to 2026-12-03 | Claude (Anthropic), via claude.ai / Claude Code (cloud session linked to the author's PC; configured model claude-opus-5-5) | Interpretation of confirmatory, replication and sensitivity results; code check of the resize gate; usability fix in 11_analyse.py; analysis of alpha01/cpumax run files in a sandbox (identical to the PC for the primary run) | results/, reports/, reports/sandbox/, Paper2 project docs 09–13 | Yes (analysis text, one code change) | All policy runs were executed by the author on his PC; author approved the results wording (3 Dec) |
| 2026-12-02 to 2026-12-04 | Same | Manuscript drafting (sections 3–6), journal research, structured literature search in OpenAlex | manuscript/14_…, Paper2 project docs 14–16 | Yes (manuscript text) | [PENDING: all three authors read, verify and approve the full manuscript; every citation checked against its DOI] |
