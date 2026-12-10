"""Appel minimal à Ollama (API locale), sans dépendance externe."""
import json
import os
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")


def chat(messages: list[dict], model: str = MODEL_NAME, temperature: float = 0.0,
         seed: int = 42, tools: list | None = None, timeout: int = 300) -> dict:
    """Envoie une conversation à Ollama et renvoie le message de réponse."""
    payload = {"model": model, "messages": messages, "stream": False,
               "options": {"temperature": temperature, "seed": seed}}
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["message"]
