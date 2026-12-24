# Neural Commits Bridge

A local inference and memory gateway for Ollama and FreeHand. Forward ordinary
requests to Ollama and route registered procedure requests to a compatible
native runner. Stage an explicit claim, admit it against an independently
reviewed receipt, and switch or roll back the active revision without
rebuilding the model.

The stock adapter sends an allowed-result JSON schema to Ollama. The current
question or formatting instruction goes in the prompt. The approved answer
goes in the schema. A read pins an immutable revision when it begins and validates
the complete returned object before releasing it to the client.
[Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

## Run locally

Requires Python 3.11 or later and a local Ollama server with the model already
installed. The service binds to IPv4 loopback and the model endpoint must also
be on loopback. The default state path is
`~/.local/state/neural-commits-bridge`.

```sh
uv tool install git+https://github.com/robit-man/neural-commits-bridge@v0.2.0
neural-commits-bridge init --model robit/qwen4-35b-a3b-obliterated
neural-commits-bridge probe
neural-commits-bridge serve
```

Use `--state` before the command to keep separate catalogs for separate models
or workflows. Set `--port` during initialization if port 8765 is in use. `init`
pins the installed tag's manifest digest. The stock adapter checks it before and
after a generation. A tag that moves needs a new binding. Requests through
ollama-unify use its background/yield class.

## Route a FreeHand workflow

Point FreeHand's OpenAI Chat connection at `http://127.0.0.1:8765/v1`.
Unaffiliated chat requests and model discovery go to the Ollama origin
selected at `init`. Model names, tool calls, streaming output, and
ollama-unify progress and retry signals pass through.

For a registered workflow, place a `routing.json` file in the bridge state
directory or select it with `serve --routes PATH`. Set `model` to the name
FreeHand uses and `runner_model` to the name served by the native provider
when these differ.

```json
{
  "scopes": {
    "Relay-972EF14CC63E": {
      "model": "robit/qwen4-35b-a3b-obliterated:latest",
      "origin": "http://127.0.0.1:8766",
      "runner_model": "qwen4-ncq2-workflow"
    }
  }
}
```

Configure the matching scope and the bridge API base in FreeHand 0.1.20
or later. FreeHand sends the scope in `X-FreeHand-Workflow-Scope`, outside
the model prompt. The bridge checks the registered scope and requested
model before selecting a runner. A missing registration, model mismatch
or unavailable runner returns a request error. The provider independently
checks the active Neural Commit against its binding and uses its frozen
policy until that scope has an approved head.
[FreeHand workflow configuration](https://github.com/robit-man/FreeHand/blob/main/docs/config.md#commands-trust-and-hooks) ·
[Native procedure provider](https://github.com/robit-man/neural-commits/blob/ncq2/es-planning/docs/FREEHAND-LIVE-QUALIFICATION.md#serving-a-released-scope)

To let the bridge manage a runner, add a `command` array to the route.
Supply the native provider's command as an absolute executable followed
by its arguments. Use the same scope, port, model, runtime, workspace and
backplane as the provider configuration. The bridge starts the process
on the first scoped request, waits for its registered model to appear
at `/v1/models`, and keeps it resident. It stops managed processes on
service shutdown. Routes with the same endpoint share the same runner
command. For a CUDA runner use the host's broker-wrapped command so the
process acquires and releases its GPU lease.

Keep the bridge and runners on loopback. A scope identifies the local
workflow; the application verifier controls which revisions qualify for
publication. Claim reads and proposals continue to use the private
bearer credential described below.

## Stage, approve, read and roll back

A proposal is a JSON document with five fields:

```json
{
  "scope": "lab/voltimeter-7/voltage",
  "value": "37 volts",
  "status": "reported",
  "evidence_digest": "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
  "source": "Synthetic lab fixture"
}
```

`stage` returns the candidate ID and expected active reference. The independent
receipt uses the same shape and comes from the reviewer or verifier that can
attest the source. The local operator decides what warrants `verified`.
`approve` checks the receipt and the selected adapter's exact readback before
advancing the reference. A report can remain `reported`. A replacement of a
verified revision requires verified status.

```sh
neural-commits-bridge stage proposal.json
neural-commits-bridge approve "$CANDIDATE" --receipt independently-reviewed.json
neural-commits-bridge inspect lab/voltimeter-7/voltage
neural-commits-bridge rollback lab/voltimeter-7/voltage "$ANCESTOR" --epoch "$CURRENT_EPOCH"
```

With the matching [FreeHand client](https://github.com/robit-man/FreeHand):

```sh
freehand memory status
freehand memory read lab/voltimeter-7/voltage --field value
freehand memory propose proposal.json
```

For a custom state directory, point `FREEHAND_MEMORY_CONNECTION` at its
`client.json`. The file contains a private bearer credential. It gives local
clients access to explicitly scoped reads and unapproved proposals. Approval
and rollback run as local operator commands. Keep separate state directories
and operating-system accounts where clients need separate access.

### Local API v1

| Endpoint | Input | Output |
| --- | --- | --- |
| `GET /health` | None | Protocol, adapter, model |
| `POST /v1/claims/read` | `scope`, explicit `fields` array of `value` and/or `status`, optional `question` | Scope, revision, epoch, selected fields |
| `POST /v1/claims/propose` | Claim JSON | Candidate ID and expected reference |

The POST endpoints use `Authorization: Bearer …` from `client.json`. Scope
selection comes from a caller's explicit request. The free-form semantic
router is outside this release.

## Bring a learned projector

The optional projector compiler reads the Neural Commits
`experimental-q4-claim-projector-v1` export. It uses the reduced FP32 keys and
coefficients to find the agreed token at each stored position, decodes those
tokens with the GGUF vocabulary, verifies the reported or verified marker,
and stages the resulting exact claim for independent approval. The export's
tensor hash, GGUF digest, input shape, and installed Ollama model are checked.
The compiler executes locally and reads the vocabulary without loading model
weights.

Install the optional dependencies with
`uv tool install 'neural-commits-bridge[projector] @ git+https://github.com/robit-man/neural-commits-bridge@v0.2.0'`.
Build the tokenizer utility against the llama.cpp headers matching the
installed library. For Ollama 0.40.21 on the measured host that was
`59b716523f1ba73be12a9f0f51eb4c072b7fa523`.

```sh
cc -O2 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  tools/detokenize-gguf.c -L"$OLLAMA_LIB" -Wl,-rpath,"$OLLAMA_LIB" \
  -lllama -lggml -lggml-base -o detokenize-gguf

neural-commits-bridge stage-projector --bundle "$BUNDLE_DIR" \
  --scope "$SCOPE_DIGEST" --gguf "$GGUF" --detokenizer ./detokenize-gguf \
  --cpu-plugin "$GGML_CPU_PLUGIN" --evidence-digest "$EVIDENCE_DIGEST" \
  --source "Independently reviewed fixture"
```

The bundle contains `manifest.json` and `memory.safetensors`. Its manifest
names the format, exact `gguf` SHA-256, `tensor_sha256`, and scope-keyed
`entries` with the approved source head and status. Each scope's tensors are
named by its 64 hex digits followed by `.keys`, `.coefficients`, `.positions`,
and `.tokens`. The scope status is checked against the actual decoded tokens.
The approved revision records the imported tensor digest.

## Compatibility

| Path | Binding and support |
| --- | --- |
| Stock Ollama exact claims | One adapter for local models that pass the structured-output probe. Typed claim releases bind the installed model digest. |
| Learned claim compilation | Same stock read path. A compatible exported head, the original GGUF vocabulary, and independent claim approval are required. |
| Live activation-conditioned inference | The gateway routes a registered scope to a local activation-aware runner. The runner checks the approved readout's checkpoint, tokenizer, precision, and runtime binding. |

The stock path implements exact scoped recall and persistent revisions. Workflows
that learn from live hidden activations or alter action scores use the native
integration. The companion keeps the claim catalog and training and serving
bindings separate from FreeHand chat history.

## Development

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Tests use isolated local stores and simulated inference endpoints.

## Behavior transfer

The optional `neural-commits-transfer/v1` profile records host observations
independently of the provider. In-process hosts use `Observations.record`,
`Observations.recent` and `RuntimeClient.capabilities` from
`neural_commits_bridge.transfer`. The authenticated loopback companion also
exposes `POST /v1/transfer/observe` and `GET /v1/transfer/observations`.
Observation rows contain request and session references. The originating
host keeps the actual conversation and tool results.

The model runtime is a separate local process with its own exact checkpoint
binding and independent admission gate. An ordinary completion confirms an
application with the `X-Neural-Transfer-Applied` response header. The host
supplies applicability metadata outside conversation messages. Neither
a captured outcome nor a registered route grants admission.

Discover a matching [standalone Neural Commits engine](https://github.com/robit-man/neural-commits)
using `neural_commits_bridge.engine.discover(source, model)`. The bridge reads a
private owner-only descriptor and checks the engine's binding and available
capabilities. A harness can use `RunOutbox` to retry references after a restart.
Evidence assessment, cold qualification and activation selection are owned by
the Neural Commits engine.

See the [generalized transfer work orders](docs/GENERALIZED-TRANSFER.md).
