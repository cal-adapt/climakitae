# Maintainers Guide

This document covers release tagging, deployment, third-party integrations, and ongoing maintenance responsibilities for **climakitae**.

---

## Contents

- [Release Cadence](#release-cadence)
- [Versioning](#versioning)
- [Tagging a Release](#tagging-a-release)
- [Publishing to PyPI](#publishing-to-pypi)
- [Zenodo (DOI Archiving)](#zenodo-doi-archiving)
- [Codecov (Coverage Tracking)](#codecov-coverage-tracking)
- [Documentation](#documentation)
- [CI Workflows Overview](#ci-workflows-overview)
- [Secrets and Credentials](#secrets-and-credentials)
- [Dependency Management](#dependency-management)
- [Branch and PR Strategy](#branch-and-pr-strategy)
- [AI Policy Enforcement](#ai-policy-enforcement)
- [Checklist: Full Release](#checklist-full-release)

---

## Release Cadence

Publish a new release **approximately every two months**, or sooner when any of the following conditions are met:

- A significant new feature lands in `main`
- A security vulnerability or critical bug is fixed
- A breaking change to the public API is merged
- A required dependency releases a breaking update that we need to track

Minor patch releases (e.g. `1.4.1`) may be issued at any time for regressions or documentation fixes without waiting for the two-month window.

---

## Versioning

climakitae uses **[`setuptools_scm`](https://github.com/pypa/setuptools-scm)** — the version is derived automatically from git tags. There is no version number to edit manually.

Version format follows [Semantic Versioning](https://semver.org/):

| Change type | Example bump |
|-------------|-------------|
| Bug fix, documentation | `1.4.0` → `1.4.1` |
| New feature, backward-compatible | `1.4.1` → `1.5.0` |
| Breaking API change | `1.5.0` → `2.0.0` |

---

## Tagging a Release

1. **Ensure `main` is green.** All CI checks on the `main` branch must pass before tagging.

2. **Write release notes.** Summarize what changed since the last tag. Include:
   - New features and their notebook/API examples
   - Bug fixes with issue references (e.g. `Fixes #123`)
   - Breaking changes (if any) with migration guidance
   - Dependency bumps that affect users

3. **Create and push the tag:**

   ```bash
   git checkout main
   git pull origin main
   git tag -a v1.5.0 -m "Release v1.5.0 — <one-line summary>"
   git push origin v1.5.0
   ```

   The annotated tag message becomes the default release title on GitHub.

4. **Create a GitHub Release** from the tag:
   - Go to **Releases → Draft a new release** on GitHub.
   - Select the tag you just pushed.
   - Paste the release notes.
   - Click **Publish release**.

   Publishing the release triggers the [`publish.yml`](.github/workflows/publish.yml) workflow, which builds the package and uploads it to PyPI automatically.

5. **Verify PyPI.** After the workflow completes (~5 min), confirm the new version appears at <https://pypi.org/project/climakitae/>.

---

## Publishing to PyPI

The [`publish.yml`](.github/workflows/publish.yml) workflow runs automatically on every published GitHub release. It:

1. Runs the basic test suite (`-m "not advanced"`). **These tests do not block the release:** the step ends with `|| echo "Tests failed but continuing"`. Confirm that CI on `main` is green before you publish a release.
2. Builds the wheel and sdist with `python -m build`
3. Validates the artifacts with `twine check`
4. Publishes via **[PyPA Trusted Publishing](https://docs.pypi.org/trusted-publishers/)** — no API token is stored in the repo

**Trusted Publishing** is configured directly on PyPI under the `climakitae` project. If you need to add a new publisher (e.g. a different org or repo), update the trusted publisher settings at <https://pypi.org/manage/project/climakitae/settings/publishing/>.

To trigger a publish manually without creating a release (e.g. testing the workflow), use the `workflow_dispatch` trigger from the Actions tab.

---

## Zenodo (DOI Archiving)

climakitae is archived on **[Zenodo](https://zenodo.org/)** to provide citable DOIs for academic work.

### How it works

Zenodo is connected to this GitHub repository via the Zenodo GitHub integration. Each time a **GitHub Release** is published, Zenodo automatically archives a snapshot and mints a new DOI for that version. The top-level DOI (the "concept DOI") always resolves to the latest version.

### First-time setup (already done — for reference)

1. Log into Zenodo with the org GitHub account.
2. Go to **Settings → GitHub** and toggle the `cal-adapt/climakitae` repository on.
3. Optionally add a `.zenodo.json` metadata file to the repo root to pre-populate author list, license, keywords, etc. (see below).

### `.zenodo.json`

To control the metadata that Zenodo captures, add a `.zenodo.json` file to the repo root. Example:

```json
{
  "title": "climakitae: Climate Data Analysis Toolkit for Cal-Adapt",
  "description": "A Python toolkit for accessing and analyzing downscaled CMIP6 climate data for California via the Cal-Adapt Analytics Engine.",
  "license": "BSD-3-Clause",
  "creators": [
    {
      "name": "Cal-Adapt Analytics Engine Team",
      "affiliation": "Eagle Rock Analytics / Lawrence Berkeley National Laboratory"
    }
  ],
  "keywords": ["climate", "California", "CMIP6", "downscaling", "WRF", "LOCA2", "xarray"],
  "related_identifiers": [
    {
      "identifier": "https://pypi.org/project/climakitae/",
      "relation": "isSupplementTo",
      "scheme": "url"
    }
  ]
}
```

### Citing

After each release, update the citation badge in `README.md` with the new version DOI from Zenodo.

---

## Codecov (Coverage Tracking)

Test coverage is reported to **[Codecov](https://app.codecov.io/gh/cal-adapt/climakitae)** on every push to `main`.

### How it works

The [`ci-main.yml`](.github/workflows/ci-main.yml) workflow runs `pytest --cov --cov-branch --cov-report=xml` and then uploads the `coverage.xml` artifact to Codecov using `CODECOV_TOKEN`.

### Secrets

`CODECOV_TOKEN` is stored as a repository secret in GitHub Settings → Secrets and Variables → Actions. If the token expires or is rotated, update it there. The token can be found or regenerated at <https://app.codecov.io/gh/cal-adapt/climakitae/settings>.

### Coverage targets

- **Soft target**: ≥ 80% overall coverage
- PRs that drop coverage by more than a few percentage points should include new tests to cover the added code

### Reading coverage reports

- The Codecov bot posts a summary comment on each PR.
- The [`.coveragerc`](.coveragerc) file controls which files are included and excluded from measurement.

---

## Documentation

Hosted at <https://cal-adapt.github.io/climakitae/>. Deployed automatically by the [`docs-mkdocs.yml`](.github/workflows/docs-mkdocs.yml) workflow on every push to `main` and on every `v*` tag.

- Source: `docs-mkdocs/` directory + `mkdocs.yml`
- Configuration: [`mkdocs.yml`](mkdocs.yml)
- Local preview: `uv run --extra docs mkdocs serve` (from repo root)
- Strict build (mirrors CI): `uv run --extra docs mkdocs build --strict`
- Requirements: the `docs` extra in `pyproject.toml` for local builds; `docs-mkdocs/requirements-mkdocs.txt` for the CI workflows

For releases, make sure all new public symbols have NumPy-style docstrings before tagging — the docs build will fail otherwise.

---

## CI Workflows Overview

| Workflow | File | Trigger | What it does |
|----------|------|---------|--------------|
| `ci-main` | [`ci-main.yml`](.github/workflows/ci-main.yml) | Push to `main` | Black lint + full test suite on Python 3.12 & 3.13 + Codecov upload |
| `ci-not-main` | [`ci-not-main.yml`](.github/workflows/ci-not-main.yml) | Push to any non-`main` branch; PR events (synchronize, reopened, labeled, unlabeled) | Black lint + basic tests (`not advanced`) on Python 3.12 & 3.13 |
| `ci-not-main-pr` | [`ci-not-main-pr.yml`](.github/workflows/ci-not-main-pr.yml) | PR events (synchronize, reopened, labeled, unlabeled) | Black lint + basic tests always; advanced tests added when PR has **"Advanced Testing"** label |
| `publish` | [`publish.yml`](.github/workflows/publish.yml) | GitHub Release published (or manual dispatch) | Basic tests (non-blocking) → build wheel + sdist → `twine check` → publish to PyPI via Trusted Publishing |
| `docs-mkdocs` | [`docs-mkdocs.yml`](.github/workflows/docs-mkdocs.yml) | Push to `main` or `v*` tag (or manual dispatch) | Builds MkDocs site and deploys to GitHub Pages |
| `docs-check` | [`docs-check.yml`](.github/workflows/docs-check.yml) | PRs touching `docs-mkdocs/**`, `mkdocs.yml`, or `docs/requirements-mkdocs.txt` | Strict MkDocs build (warnings as errors) + Lychee external link check |
| `docs-coverage-check` | [`docs-coverage-check.yml`](.github/workflows/docs-coverage-check.yml) | PRs touching `climakitae/**/*.py` (or manual dispatch) | Flags public modules with no docs-mkdocs coverage; report-only, does not fail the build |
| `send-issues-to-slack` | [`send-issues-to-slack.yml`](.github/workflows/send-issues-to-slack.yml) | Issue opened | Posts a Slack notification to the team channel |

---

## Secrets and Credentials

| Secret name | Used by | Notes |
|-------------|---------|-------|
| `CODECOV_TOKEN` | `ci-main.yml` | Codecov upload; rotate at <https://app.codecov.io/gh/cal-adapt/climakitae/settings> |
| `SLACK_BOT_USER_OAUTH_ACCESS_TOKEN` | `send-issues-to-slack.yml` | Slack bot token for issue notifications; rotate in the Slack app settings |
| *(none for PyPI)* | `publish.yml` | Uses PyPA Trusted Publishing — no token needed |

Secrets are managed under **GitHub → Settings → Secrets and Variables → Actions**. Do not commit credentials or tokens to the repository.

---

## Dependency Management

climakitae uses **[uv](https://docs.astral.sh/uv/)** for environment management. Dependencies and their version ranges live in `pyproject.toml`.

- `uv.lock` is **not** committed. It was removed from the repository in `4b802fd2`. CI installs from `pyproject.toml` with `uv pip install -e ".[dev]"`, so each CI run resolves the newest versions that the ranges allow.
- After adding or removing a dependency in `pyproject.toml`, run `uv sync` locally and run the basic test suite before you open the PR.
- Review the `dependencies` list in `pyproject.toml` before each release. Remove version upper-bounds that are no longer necessary, and tighten any that are required for correctness.

---

## Branch and PR Strategy

- `main` is the stable, deployable branch. Direct pushes are prohibited; all changes come through PRs.
- Feature branches: `feature/<short-description>`
- Bug fix branches: `fix/<short-description>`
- Documentation branches: `docs/<issue-or-description>`
- Squash-merge is preferred to keep the `main` history readable.

The **"Require PR"** repository ruleset on the default branch enforces these rules (GitHub → Settings → Rules → Rulesets):

- **Two approving reviews**, and at least one approval from the **Analytics** team.
- Required status checks: `test (Python 3.12)` and `test (Python 3.13)`.
- No force pushes and no branch deletion.
- Organization admins and the repository admin role can bypass the ruleset. Use the bypass only for emergencies.

---

## AI Policy Enforcement

The [AI Policy](AI_POLICY.md) states that each PR must have a human pilot and that we do not accept PRs from autonomous agents. As a maintainer:

- Close PRs that an autonomous agent opened with no human pilot. Link to `AI_POLICY.md` in the closing comment. Do not review the code.
- Check the human-pilot checkbox and the AI disclosure in each PR description. If an item is missing, ask the author to add it before you review.
- If the author cannot explain their change when you ask, request that they remove that part or close the PR.
- Only maintainers can start a cloud agent (for example, the GitHub Copilot coding agent) that opens a PR. The maintainer who starts the agent owns the PR, and a second maintainer must approve it before merge.
- If a contributor repeatedly submits agent-generated work with no human pilot, you can block them from the repository. Tell the other maintainers first.

---

## Checklist: Full Release

Use this checklist when cutting a release:

- [ ] All CI checks on `main` are green
- [ ] `pyproject.toml` dependency ranges reviewed
- [ ] Release notes drafted
- [ ] NumPy docstrings present on all new public symbols
- [ ] `black climakitae/ tests/` and `isort --profile black climakitae/ tests/` pass locally
- [ ] Advanced tests pass (`uv run python -m pytest -m "advanced"`)
- [ ] MkDocs strict build passes and the preview looks correct (`uv run --extra docs mkdocs build --strict`, `uv run --extra docs mkdocs serve`)
- [ ] Zenodo metadata is accurate (`.zenodo.json`, if you added one)
- [ ] Version bump is correct per semver (setuptools_scm reads the tag automatically)
- [ ] Annotated git tag pushed: `git tag -a vX.Y.Z -m "..." && git push origin vX.Y.Z`
- [ ] GitHub Release published from the tag (triggers PyPI publish)
- [ ] New version visible on PyPI within ~5 minutes
- [ ] New Zenodo DOI visible after release (check <https://zenodo.org/search?q=climakitae>)
- [ ] Codecov badge and citation DOI in `README.md` updated if needed
- [ ] Relevant `cae-notebooks` notebooks tested against the new release
