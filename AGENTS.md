# AGENTS.md: grpc-vlm-convert

The v1 server is implemented in this repo (C++ in `src/`, tests in
`tests/`, proto in `proto/`). The specs in `docs/` remain the source of
truth for behavior; when code and a spec disagree, fix the spec or the
code, not both silently.

## Read this first, in order

1. This file
2. `docs/architecture.md`: fleet boundary, language, what we refuse to own
3. `docs/design.md`: wire API, Document mapping, tests
4. `docs/guidelines.md`: fleet rules (streaming, proto, git, tests)

Do not start coding until those four are in your context. If architecture
and an existing sibling disagree on *process* (diskless, health, buf),
follow the sibling. If they disagree on *product* (live stream, Document
plane), follow architecture.md.

## This service

gRPC VLM convert collector: vision-language-model page parse into the
gRParse Document data plane.

- **Language:** C++ mapper plus an HTTP/gRPC client to a VLM server. Prefer PNG pages from the caller; PDF rasterize is the fallback.
- **Copy from:** `/work/main/grpc-services/gRParse` (Document, page stream). Prompt and response-shape behavior is specified in `docs/design.md` and pinned by the tests.
- **Stack:** Alternate parse, not enrichment. Preset enum + preset_raw. No Hugging Face download at RPC time. FAILED_PRECONDITION if no endpoint.
- **Live stream:** PageStarted / PageDocument as *that page's* VLM returns (out-of-order OK with page_no). ConvertComplete trailer. Do not wait for the last page.

## Definition of done (v1)

ConvertPages stream, fake VLM returning canned DocTags + markdown, page-2
failure does not block page 3, health + reflection, Dockerfile. All of
this ships; keep it green.

Also: README with build/run; proto lint clean; tests that fail if someone
turns the stream back into a batch (assert an event before the input is
fully consumed, or per-item events before Complete).

## Workspace

Checkout path: `/work/main/grpc-services/grpc-vlm-convert`.
Git: `origin` = Forgejo (push `main` here). `github` = GitHub mirror.
Never merge GitHub `main`. See `docs/guidelines.md`.

gRParse wiring (`COLLECTOR_*` enum, endpoint env) is a **follow-up**.
The working server lives in this repo.

## Pull requests, reviews and merges

- A draft is work in progress. No CI builds it, because every build here compiles gRPC first.
- Every pull request shows its receipts: the tests its author wrote for it, and
  the run in which they passed. A reviewer's `PASS` means that the reviewer
  checked that those tests really exercise the function and its edge cases.
- A pull request with green checks, two real reviews and no open finding goes
  straight into main, and main is merged into `develop` afterwards. It gets the
  whole CI. It needs no new run when its last one is recent and main has hardly
  changed since.
- `develop`, which is based on main, is for changes that need testing together.
- A pull request that is ready is merged into one of the two. Whoever merges it
  closes its issues, with what proves them done. What is found on the way is
  fixed in the same pull request, not put into a follow-up issue.
- The long CI does not run on the way into `develop`. `scripts/ci-plan.sh` lists what runs
  when. Run the tests on your own machine before you call a pull request ready.
- The merged version on `develop` gets two to three review passes, by how
  complex it is, from different reviewers who did not write it. They are posted
  on the pull request from `develop` to main. It is merged with two `PASS`
  verdicts at its head, no unresolved `BLOCK`, and green checks. If main has
  something that `develop` lacks, it is merged into `develop` first. Afterwards
  `develop` is brought up to main.
- Dependency bumps keep the rule that gRParse's `AGENTS.md` gives for them.
- A pull request that breaks `develop` is reverted there, and the rest goes on
  without it.
- Nothing is pushed to main. An urgent fix is a pull request like any other.
- A reviewer may fix a draft, and says so in a comment on it before starting.
- A `BLOCK` means a problem in the code, and the reviewer names it: the file
  and the behaviour that is wrong. CI that has not finished, a reviewer
  standing aside or recusing, and a conflict are not a `BLOCK`.
- A new commit alone does not resolve a `BLOCK`. Its reviewer withdraws it
  with a later `PASS`, or a reviewer of the new head says in the `PASS` that
  the finding is fixed.
- No test is removed or weakened to make any of this pass.
- No script checks these rules in this repository yet. They come before any
  other line in it about pushing to `main` or merging it, here or on Forgejo.
