# Changelog

All notable changes to CodeKB are recorded in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
CodeKB is versioned as a single unit: one version covers the backend, frontend, and
infrastructure together.

## [Unreleased]

<!-- Add entries here as changes merge to main. Group them under the headings
     below (omit any that are empty). On release, rename this section to the new
     version with a date and start a fresh Unreleased section. -->

### Fixed

- Several threads that need the same space at once (for example concurrent
  `get_space` or `get_analysis_status` calls while a space is not yet in memory)
  now load it once instead of each reading and building it from storage. This
  cuts duplicate load time and peak memory, and different spaces still load in
  parallel.

- The analysis, space and hyperspace REST routes (`POST /api/spaces/{id}/refresh`,
  `GET /api/spaces/{id}/status`, `GET /api/spaces/{id}/knowledge-base`,
  `GET /api/spaces/{id}/overview/{doc_key}`, `POST /api/spaces/{id}/generate-overview`,
  `POST /api/spaces/upload-url`, `POST /api/spaces/upload`, `GET /api/spaces/{id}`,
  `DELETE /api/spaces/{id}` and `POST /api/hyperspaces`) and the `load_knowledge_base`
  MCP tool no longer block the asyncio event loop while they read or write S3, so one
  slow call no longer delays every other request of the process.

- A knowledge base without a stored call graph now builds its call graph once when
  several threads need it at the same time. Before, each thread built it, and a thread
  that read the graph during a build could get a result with missing calls.

- The query REST routes (`GET /api/spaces/{id}/components`,
  `GET /api/spaces/{id}/components/{name}`, `GET /api/spaces/{id}/components/{name}/flow`,
  `GET /api/spaces/{id}/components/{name}/deps` and `GET /api/spaces/{id}/search`) and the
  MCP tools `find_component`, `search_components`, `list_components`, `show_component`,
  `get_stats`, `list_hyperspaces`, `get_space_details`, `get_hyperspace_details`,
  `trace_flow`, `show_dependencies` and `get_call_graph_with_source` no longer block the
  asyncio event loop while they load a space, read S3 or the vector store, or read
  source files.

- The query REST routes (`GET /api/spaces/{id}/components`,
  `GET /api/spaces/{id}/components/{name}`, `GET /api/spaces/{id}/components/{name}/flow`,
  `GET /api/spaces/{id}/components/{name}/deps` and `GET /api/spaces/{id}/search`) and the
  MCP tools `find_component`, `search_components`, `list_components`, `show_component`,
  `get_stats`, `trace_flow`, `show_dependencies` and `get_call_graph_with_source` now
  share one load when several requests need a space that is not in memory. A request
  that waits for that load holds no thread. When the load fails, each request that
  waited for it fails (before: each request tried the load again). At most two of these
  loads run at one time, so a load for one more space waits for a free load thread.
  `GET /api/spaces/{id}/search` now loads the space before its vector query, so a space
  with no knowledge base gets 404 also when the vector query fails (before: 500).

## [1.2.0] - 2026-12-01

### Added

- The C# parser indexes more of the language: enum members (as constants),
  delegates (as interfaces), and a positional record's parameters (as member
  variables), so these symbols appear in the catalog alongside the rest.
- Strict coverage gate for summarization: a run now fails with
  `incomplete_coverage` when an eligible function or method is left without a
  generated description, instead of completing with silent gaps. Coverage (N/N)
  is surfaced on the pipeline status.
- English and Japanese UI, with a language switcher in the header that is
  remembered in the browser. New spaces can set an output language for
  generated descriptions and the Space Overview (`analysis_language`,
  `overview_language`), and refresh keeps it. The overview language can also be
  chosen when generating or regenerating an overview.

### Changed

- The `list_spaces` and `list_hyperspaces` MCP tools return one page at a time
  instead of every record, so they stay usable with thousands of spaces. Items
  carry only the fields needed to pick one (full detail stays in
  `get_space_details` / `get_hyperspace_details`), sorted by id with offset
  paging and `has_more` / `next_offset`. The page size is set by the server
  (`mcp.list_page_size`, default 100). The REST API is unchanged.
- The `find_component`, `show_component`, and `search_components` MCP tools
  return the generated business description instead of the heuristic
  placeholder text, matching the REST API and semantic search.
- Removed the `overwritten_components` statistic from `status.json` and the
  `get_stats` / `get_space_details` MCP tools. It always reported 0.

- Summarization sizes its input batches by an operator-configured token budget
  (`CODEKB_SUMMARIZATION_INPUT_TOKEN_BUDGET`) instead of a character ceiling, so
  a batch fits the model's context window. Oversized groups are split and
  reconciled adaptively, down to one function per call, and stop re-sending once
  a round makes no progress. Packed call-graph context uses a compact JSON
  format. Replaces `summarization.max_input_chars`.
- Raised the Bedrock output cap (`CODEKB_BEDROCK_MAX_TOKENS`) to 128000.

### Fixed

- C# member and parameter names were taken from the type when the type was a
  simple name (`DateTime CreatedAt` indexed as `DateTime`), which collapsed
  distinct members onto one id and lost source, calls, and descriptions for the
  rest. Names are now read from the declaration's `name` field.
- C# extension-method calls (`value.Slugify()`) were missing from the call
  graph; they now resolve to the extension method's definition.
- Kotlin extension properties were indexed without their receiver type, so
  `val Order.isEligible` got the same id as `fun isEligible` in the same file
  and replaced it, losing the function's source, calls, and description. The id
  now includes the receiver (`Order.isEligible`), as it already did for
  extension functions. V2 spaces only.
- Kotlin companion object members were indexed as class members, so a companion
  member and a class member with the same name shared an id and one was lost.
  Companion members now carry the companion's name in the id
  (`Order.Companion.create`, or `Shop.Factory.open` for a named companion), and
  calls such as `Order.empty()` still resolve. V2 spaces only.
- A field or property and a method with the same name in one class shared an
  id, so one was lost along with its source, calls, and description. The
  field now gets its kind as a suffix (`Foo.bar#variable`, `Foo.BAR#constant`)
  while the method keeps its id, and a bare call `bar()` resolves to the
  method. V2 spaces only.
- Summarization retry and batch-packing edge cases, including identical
  oversized prompts being re-sent.
- Git URL validation rejects URLs whose allowlisted host could differ from the
  host git connects to: a percent-encoded user name or host, or an authority
  that `urlparse` and git split differently (such as
  `ssh://git@github.com?@evil.example.net/...`). A malformed bracketed host now
  returns a validation error.
- OAuth `code` and `state` values no longer appear in traces or the DEBUG
  request log. FastAPI's built-in telemetry, which recorded the raw query
  string, is turned off.
- A space that failed during upload or deletion lost its owner and provenance
  in `status.json`. The failed status now keeps them, so the owner can still
  see the space and retry.

## [1.1.0] - 2026-11-27

### Added

- Human-friendly `display_name` labels for components in the UI and REST API,
  derived from the component id (parent-qualified, with file-hash and overload
  suffixes stripped). Not persisted and not exposed to the service, MCP tools, or
  the agent, so it stays a presentation-only concern.

### Changed

- Newly minted component ids use an angle-bracket path-hash prefix
  (`stem<digest>`). Existing ids keep their legacy form across a refresh, and V1
  spaces and full-index creation are unaffected.
- Component names are now derived from the id; the separately persisted `_name`
  field was removed. Overload discriminators use a `#` separator.
- `search_components` in the MCP layer strips the `space_id::` prefix before
  matching, so patterns match ids the same way the UI does.
- Third-party log level can be set independently of `CODEKB_LOG_LEVEL`.
- Authorization allow decisions log at DEBUG; denies stay at INFO.
- Upgraded `aws-opentelemetry-distro` to 0.24.0.
- Bumped frontend dependencies (vite, react-router, katex, mermaid).

### Fixed

- `display_name` now shows in Semantic Search and Global Search results.
- Stale component details are cleared when a new search starts.
- CDK deployment validation findings.
- `setup_aws.sh` IAM policy grants `GetIndex` on the index ARN and
  `kms:DescribeKey`.
- Local setup docs and the SPA route used by the e2e test.

## [1.0.0] - Initial baseline

First tracked release. Established the baseline feature set:

- Space Overviews: generated Markdown covering a codebase's business overview,
  application architecture, technology stack, and deployment architecture.
- Semantic code search over components by intent.
- Agent Hopper chat agent grounded in analyzed code, with an Impact Analysis mode.

[Unreleased]: https://github.com/awslabs/codekb/compare/v1.2.0...HEAD
[1.2.0]: https://github.com/awslabs/codekb/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/awslabs/codekb/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/awslabs/codekb/releases/tag/v1.0.0
