# Custom Skills

Project-local custom skills live in this directory.

Future skills should live here when they provide reusable Codex behavior that is independent of one run, for example:

- literature evidence extraction workflow,
- mmCIF validation workflow,
- protein benchmark analysis workflow,
- final submission audit workflow.

Each skill should include its own `SKILL.md` and any supporting scripts or templates.

Implemented skills:

- `submission-audit/`: final package and report-grounding checks for competition
  submissions.


# End of file: documents the project-local skills extension point.
