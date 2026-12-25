# Generalized Neural Commits bridge work orders

Depend on the [NC-12 transfer profile](https://github.com/robit-man/neural-commits/blob/main/spec/12-transfer.md).
Keep v1 exact claims and registered-workflow routing as independent compatibility surfaces.

## BT-1 · Host observation and authority

- Anchor to the current `protocol.py` bounded request contract and private `Store`
  behavior. Provide an independent observation store using a bounded idempotent
  append API. Use canonical event digests. Keep exact transcripts in the host
  session store. Persist pointers and decision metadata, including failures and
  whether an independent checker has assessed the event.
- Check Freehand's `runtime/agent.py` journal and `hooks.py` shared boundaries.
  Capture across headless, TUI and Web without modifying prompts or exposing the
  write capability through a model tool. Capture should work offline without a
  service or a specific provider. Admission must remain an operator/runtime action.
- Verify duplicate writes, malformed input, privacy, retention, failure fallback
  and simultaneous sessions at the shared entry points.

## BT-2 · Runtime discovery and pass-through

- Add a versioned client to probe a statically configured loopback runtime and
  inspect its exact model capability and admission state. Disable redirects and
  proxy inheritance. Preserve the local host's original provider where a compatible
  admitted native profile is unavailable.
- Make Freehand configure native activation at the same effective-configuration
  boundary as `local_inference.accelerated`. Use the provider's existing chat,
  tool and streaming parsing. Send only host-selected applicability features in
  request metadata. Record runtime-reported applications, including the revision.
- Validate phase-specific activation summaries against the required feature
  group of their revision. The host uses the trusted request phase to show
  the coordinates that were active on a confirmed application.
- Verify the normal response and tool envelope, provider fallbacks, model mismatch,
  stale revision and unsupported requests. Never claim a revision from a settings
  switch, a selected scope or a user's prompt.

## BT-3 · Operator and inspection API

- Preserve the existing `/v1/claims/*` routes. Add narrowly typed transfer status
  and observation paths, protected by the same local trust boundary as the existing
  claim management APIs. Keep verifier input outside web and model invocation.
- Expose enough to inspect pending observations, admitted profiles and actual
  applications in web and terminal. Include the current comparison arm and completed
  evaluation count when the engine supplies them. Keep setup and reads free from
  model load and package downloads. Bundle the bridge wheel in Freehand's offline npm install.
- Verify clean runtime install with no network, protected inspection and older
  claim/catalog/rollback test suites. Record claims, observations, and native
  applications using their actual state rather than a shared success flag.

## BT-4 · End-to-end release evidence

- Build a pinned local integration from both source revisions. Verify a genuinely
  independent cold condition, rollback, and unaffected ordinary providers.
- Feed genuine Freehand usage through capture and demonstrate one new related
  task in a separate session using an admitted revision. Score frozen and active
  under equivalent model, prompt, starting workspace and tool budget. Test
  negative controls and report unsupported runtimes, misses and qualification cost.
- Treat publication as a separate release gate. Preserve captured evidence and
  generated work in the user's local qualification directory. No credentials,
  raw conversations, weights or benchmark-specific branches belong in Git.

### Runtime prerequisite checks

An admitted lesson can declare executable alternatives. The host checks
them in the actual tool environment and supplies separate executable
fingerprints. Text typed in a task cannot supply an executable fact. The
same eligibility rule applies in the bridge preflight and at inference.
Hosts recheck availability before sending a native request so a changed
environment can cause an abstention. Runtime bindings require fresh
qualification after a semantic profile change.
