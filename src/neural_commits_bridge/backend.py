"""Stock Ollama's explicit-scope, constrained-output adapter."""

import json

from .protocol import BridgeError, fields_of, hash_id, loopback_origin, request_json, require, text_field

BROKER_HEADERS = {
    "X-Ollama-Unify-Workload-Class": "background",
    "X-Ollama-Unify-Queue-Policy": "yield",
}


class OllamaBackend:
    kind = "ollama-schema-v1"

    def __init__(self, origin, model, expected_digest=None):
        self.origin = loopback_origin(origin)
        self.model = text_field(model, "model", 240)
        if ":" not in self.model.rsplit("/", 1)[-1]:
            self.model += ":latest"
        self.expected_digest = hash_id(expected_digest) if expected_digest is not None else None

    def model_digest(self):
        response = request_json(self.origin, "/api/tags", timeout=8)
        require(isinstance(response, dict) and isinstance(response.get("models"), list),
                "Ollama did not return a model inventory", 502)
        for row in response["models"]:
            if isinstance(row, dict) and self.model in (row.get("name"), row.get("model")):
                require(isinstance(row.get("digest"), str), "Ollama model digest is unavailable", 502)
                observed = hash_id(row["digest"])
                require(not self.expected_digest or observed == self.expected_digest,
                        "the Ollama model digest changed", 409)
                return observed
        raise BridgeError(404, "configured Ollama model is not installed")

    def read(self, record, fields, *, question=None):
        fields_of(fields)
        observed = self.model_digest()
        expected = {field: record[field] for field in fields}
        instruction = "Return a JSON object containing only the requested claim fields."
        if question is not None:
            instruction += "\nQuestion: " + text_field(question, "question", 4096)
        schema = {"type": "object", "properties": {
            field: {"type": "string", "enum": [value]} for field, value in expected.items()
        }, "required": list(fields), "additionalProperties": False}
        output_budget = max(64, len(json.dumps(expected, ensure_ascii=False).encode("utf-8")) + 32)
        response = request_json(self.origin, "/api/generate", {
            "model": self.model, "prompt": instruction, "format": schema,
            "raw": True, "stream": False, "think": False,
            "options": {"temperature": 0, "num_predict": output_budget},
        }, headers=BROKER_HEADERS)
        require(isinstance(response, dict) and response.get("done") is True and
                response.get("done_reason") == "stop" and response.get("model") == self.model,
                "Ollama did not finish the pinned request", 502)
        try:
            output = json.loads(response["response"])
        except (KeyError, TypeError, ValueError) as error:
            raise BridgeError(502, "Ollama returned invalid structured output") from error
        require(output == expected, "Ollama output failed the scoped claim check", 502)
        require(self.model_digest() == observed, "the Ollama model digest changed during inference", 409)
        return output
