# Review

Claude reviews a pull request in CI, and the monthly API credit of the plan pays for it. This page is for whoever asks for a review: a person, or a Claude session at work in this repository.

The workflow is `.github/workflows/review.yml`. A sentence with "shall" is a rule in EARS form.

## What the credit pays for

| Run | Who pays |
| --- | --- |
| `claude -p`, started by a step of a workflow and signed in to the Console organization | The monthly API credit |
| The Claude Code GitHub Action (`anthropics/claude-code-action`) | Not the credit. The API answers "Credit balance is too low" |
| A Claude Code session itself, in the cloud or on a desktop | The plan's own usage, not the credit |

- The terms are Anthropic's: [Monthly API credits for Max and Team plans](https://support.claude.com/en/articles/17154008-monthly-api-credits-for-max-and-team-plans).
- A session cannot spend the credit from where it runs. The sign-in exists only inside a job of this repository.
- So a session spends the credit by starting a run of the workflow.

## Ask for a review

There are three ways.

| Way | What starts the run | Which pull requests |
| --- | --- | --- |
| Mark the pull request ready | The `ready_for_review` event | One of this repository's own branches |
| Push to a pull request that is ready | The `synchronize` event | The same |
| By hand | `workflow_dispatch`, with the number | Any open one of this repository's own branches, a draft too |

By hand, from a shell:

    gh workflow run review.yml -f pr=64 -f effort=high

By hand, from a Claude session with GitHub's MCP tools:

| Tool | Input |
| --- | --- |
| `actions_run_trigger` | `method`: `run_workflow`, `workflow_id`: `review.yml`, `ref`: `main`, `inputs`: `{"pr": "64", "effort": "high"}` |
| `update_pull_request` | `draft`: `false`, to mark a pull request ready |

- `effort` is `low`, `medium` or `high`. The pull request's own events use `medium`.
- `ref` names the branch whose copy of the workflow runs. `main` has the merged copy.
- A run shows up 10 to 60 seconds after its event.

### Rules

- While a pull request is a draft, the workflow shall review it only when asked by hand.
- If a pull request comes from a fork, then the workflow shall refuse to review it.
- If a pull request is no longer open, then the workflow shall refuse to review it.
- When a second review of a pull request starts, the workflow shall cancel the first.
- The job that runs Claude shall hold no token that writes to the repository or to a pull request.
- The job that runs Claude shall read no file outside its checkout.

## What comes back

- Each finding is a comment on its line, posted by `github-actions`.
- A finding on a line outside the diff goes in one comment on the pull request. The comment names the commit it is about.
- The next review that ends writes over that comment. A review that fails leaves it as it was.
- A review with no finding posts no comment. If the one comment on the pull request exists, it then says "None."
- A review whose pull request got a push while it ran posts nothing. Where the pull request is ready, the review of the new head follows. Where it is a draft, none follows: the run carries a warning, and the findings are in its log.
- A finding is advice. Answer it on its thread or fix it, and say which.

The log of the `review` job has the rest.

| In the log | What it says |
| --- | --- |
| `total_cost_usd` | What the review took from the credit |
| `duration_ms` | How long Claude ran |
| `models` | The model that reviewed |
| `permission_denials` | The commands the review tried and the rules refused |
| The text below those | The review in its own words, then its findings as JSON |

Read the log with `get_job_logs` once the job has ended. Before that the tool answers 404.

## What it costs

| Pull request | Effort | Cost | Time |
| --- | --- | --- | --- |
| 61: 13 files, about 170 changed lines | `medium` | $0.55 | 100 s |
| 64, in three of its reviews: 2 to 4 files | `medium` | $0.26 to $0.37 | 58 to 77 s |

- A review stops at $5 (`--max-budget-usd`). A review that stops there fails its job.
- The credit is a month's. The Console's billing page shows the rest of it.
- Every push to a ready pull request is a review. So a pull request stays a draft while pushes are frequent.
- A cancelled review has still spent what it used.
- Each review writes its findings afresh. A finding that no push answered comes back in other words.
- A line that already has a comment of a review gets no second one. That finding goes in the one comment on the pull request.

## Another job on the same credit

A second workflow can run `claude -p` the same way. Copy the steps of the `review` job, and keep these.

| Keep | Why |
| --- | --- |
| `permissions: id-token: write` | The job asks GitHub for a token that names the repository and the event |
| The four `ANTHROPIC_*` ids from the repository's secrets | They name the federation rule and the workspace that pays. A log masks a secret |
| The token written to a file by `actions/github-script` | GitHub's reference names an action as what asks for that token, with `core.getIDToken`. GitHub's lasts 5 minutes, so the step writes it again every 4 |
| Claude Code started without the runner's `ACTIONS_*` variables | Two of them are the means to ask for another identity token |
| `ANTHROPIC_IDENTITY_TOKEN_FILE` | Claude Code trades the file's token for an API token of 10 minutes, and reads the file again for the next |
| `--permission-prompts none` and an `--allowedTools` list | Nobody answers a prompt in CI. Claude Code refuses what no rule allows |
| Each allowed command written out in full, with no `*` | An argument can name another host: `gh` takes one with `-R` |
| `blockReadsOutsideWorkingDirectories` in `--settings` | The identity token is a file on the runner. What a model reads can end up in what it writes |
| `--setting-sources user`, hooks off, and no `.claude` or `.mcp.json` in the checkout | The checkout is the pull request's. Its settings and hooks would otherwise run in the job |
| What the model wrote, printed between `::stop-commands::` and its end | The runner takes a line of the log that begins with `::` for a command |
| `--max-budget-usd` | The most one run may spend |
| `--output-format json` | The result carries `total_cost_usd`, `is_error`, `subtype` and `permission_denials` |
| A pinned version of `@anthropic-ai/claude-code` | A flag or a skill can change between versions |

Three things to leave out.

- **The action.** A run it starts counts as Claude Code usage, which the credit does not pay.
- **A token that writes.** The job that reads a diff or an issue gets a token that only reads, and a second job writes. Text from outside can talk a model into a command, and an allow rule matches a command's text, not what it does.
- **The ids in a file or a log.** Pass them as secrets only.

## Another repository

The federation rule names this repository, so another repository needs its own. A person does this part, in the Claude Console.

1. Make a service account and a workspace, or pick the ones this repository uses.
2. Add a federation rule for GitHub's issuer. Its subject pattern names the repository and ends in `:*`.
3. Read the subject of a real token from the Console's authentication log, and match the pattern to it. The subject of a pull request's run ends in `:pull_request`. The subject of a push ends in `:ref:refs/heads/<branch>`.
4. Store the four ids as secrets of that repository, under the names `review.yml` reads.
5. Copy `review.yml`.

A session cannot do steps 1 to 4. It has no access to the Console or to a repository's secrets.

## Things to know

- On a pull request's own event the workflow that runs is the pull request's copy. So a change to `review.yml` reviews itself.
- By hand the workflow that runs is the copy on `ref`.
- The first token lasts 5 minutes. No review has yet run longer than that, so the renewal has not run for real.
- With `--json-schema` the review still ended in a block of JSON and filled no `structured_output`. The job reads that block.
- The comments carry the icon of `github-actions`. The Claude icon belongs to the Claude GitHub App, whose token only the action gets.
