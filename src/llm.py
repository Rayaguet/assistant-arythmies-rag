"""Appel minimal à Ollama (API locale), sans dépendance externe."""
import json
import os
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
SEED = int(os.environ.get("SEED", "42"))
# compteur de tokens de la demande en cours (remis à zéro par eval.py avant chaque cas)
USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0}


def reset_usage() -> None:
    for k in USAGE:
        USAGE[k] = 0


def chat(messages: list[dict], model: str | None = None, temperature: float = 0.0,
         seed: int = SEED, tools: list | None = None, timeout: int = 300) -> dict:
    """Envoie une conversation à Ollama et renvoie le message de réponse."""
    model = model or MODEL_NAME  # lu à l'appel : l'interface peut changer de modèle
    payload = {"model": model, "messages": messages, "stream": False,
               "options": {"temperature": temperature, "seed": seed}}
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    USAGE["prompt_tokens"] += data.get("prompt_eval_count", 0)
    USAGE["completion_tokens"] += data.get("eval_count", 0)
    USAGE["llm_calls"] += 1
    return data["message"]
