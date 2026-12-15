# Neural Commits Bridge

A local companion for scoped, versioned memory with Ollama and FreeHand. Stage an
explicit claim, admit it against an independently reviewed receipt, and switch or
roll back the active revision without rebuilding the model.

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
uv tool install git+https://github.com/robit-man/neural-commits-bridge@v0.1.0
neural-commits-bridge init --model robit/qwen4-35b-a3b-obliterated
neural-commits-bridge probe
neural-commits-bridge serve
```

Use `--state` before the command to keep separate catalogs for separate models
or workflows. Set `--port` during initialization if port 8765 is in use. `init`
pins the installed tag's manifest digest. The stock adapter checks it before and
after a generation. A tag that moves needs a new binding. Requests through
ollama-unify use its background/yield class.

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
`uv tool install 'neural-commits-bridge[projector] @ git+https://github.com/robit-man/neural-commits-bridge@v0.1.0'`.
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
| Live activation-conditioned inference | Uses a runner adapter that exposes the expected hidden tensor and score adjustment point. A projector is qualified against a specific checkpoint, tokenizer, precision, and runtime. A shared adapter can cover models that expose the same compatible boundary. This release provides the stock companion and bundle compiler. The native hook remains a separate runner integration. |

The stock path implements exact scoped recall and persistent revisions. Workflows
that learn from live hidden activations or alter action scores use the native
integration. The companion keeps the claim catalog and training and serving
bindings separate from FreeHand chat history.

## Development

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Tests use an isolated local store and a simulated Ollama adapter.
