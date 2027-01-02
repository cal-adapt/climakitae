# AI Policy

This policy applies to all contributions to **climakitae**: pull requests (PRs), issues, and review comments.

## Summary

- **Each PR must have a human pilot.** A human directs the work, reviews it, and is responsible for it.
- **We do not accept PRs from autonomous agents.** The maintainers close these PRs without review.
- **You can use AI tools as assistants.** You must tell us when an AI tool wrote a large part of the change.

## What a human pilot does

The human pilot is the person who opens the PR, or the maintainer who owns it (see below). The human pilot must:

1. Decide what the change must do, and why climakitae needs it.
2. Read and understand every line of the change before they ask for a review.
3. Run the tests and examine the results. Do not only copy the output of an AI tool.
4. Explain each part of the change in their own words when a reviewer asks.
5. Write the replies to review comments, and make or approve each change that follows from a review.

If you cannot explain a part of your change, remove that part or ask for help in the PR before you ask for a review.

## What we do not accept

The maintainers close these contributions without review:

- PRs that an autonomous agent opens with no human pilot. An autonomous agent is a tool that writes, commits, or submits changes without a human who directs and reviews the work.
- PRs from bot accounts or agent accounts, except for the maintainer-started agents described below.
- Review replies, issues, or comments that an agent posts without a human who reads and approves them.

A contributor who repeatedly submits agent-generated work with no human pilot can be blocked from the repository.

## Agents that maintainers start

A maintainer can start a cloud agent (for example, the GitHub Copilot coding agent) on an issue. The agent can then open the PR. This is the only case where an agent can open a PR. The maintainer who starts the agent is the human pilot, and must:

- Be a listed maintainer of climakitae.
- Take ownership of the PR and do all the tasks in [What a human pilot does](#what-a-human-pilot-does).
- Get a review and approval from a second maintainer before merge.

Contributors who are not maintainers must open each PR from their own account and do the work as the human pilot.

## Disclosure

If an AI tool wrote a large part of the code, tests, or documentation in a PR, say so in the PR description. Tell us:

- The tool that you used.
- The parts of the change that the tool wrote.
- How you checked those parts.

A disclosure does not decrease the review standard. It helps reviewers know where to look more carefully. We review all changes to the same standard, whoever or whatever wrote them.

## Why we have this policy

climakitae gives climate scientists and planners access to downscaled climate data for California. A small error in a unit conversion, a warming-level window, or a spatial clip can give incorrect results in a climate assessment. Maintainer time for review is limited. We need a person who understands each change and answers for it.
