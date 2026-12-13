"""Démonstration interactive d'un niveau (pour la vidéo).

    py demo.py --level 2                    # pose tes questions au clavier
    py demo.py --level 0 --q "question"     # une seule question
    py demo.py --level 2 --model qwen2.5:7b

Affiche la réponse, les outils appelés, les sources et le temps de réponse.
Au niveau 2 et 3, si l'agent veut écrire dans le journal, il demande ta confirmation.
"""
import argparse
import importlib
import os
import time


def show(out: dict, seconds: float) -> None:
    calls = [c for c in out.get("tool_calls") or [] if c["name"] != "rechercher_fiches"]
    if out.get("retrieved"):
        print(f"\n  Documents trouvés : {', '.join(out['retrieved'][:5])}")
    for c in calls:
        print(f"  Outil : {c['name']}({c.get('args')}) -> {c.get('result')}")
    print("\n" + out["answer"])
    print(f"\n  ({seconds:.1f} s)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--level", type=int, required=True, choices=[0, 1, 2, 3])
    p.add_argument("--model", default="")
    p.add_argument("--q", default="")
    args = p.parse_args()
    if args.model:
        os.environ["OLLAMA_MODEL"] = args.model
    mod = importlib.import_module(f"src.level{args.level}")
    print(f"=== Niveau {args.level} — modèle {mod.MODEL_NAME} ===")
    questions = [args.q] if args.q else iter(lambda: input("\nQuestion (Entrée vide pour quitter) : ").strip(), "")
    for q in questions:
        t0 = time.perf_counter()
        if args.level >= 2:
            agent_cls = mod.RerankAgent if args.level == 3 else mod.Agent
            agent = agent_cls()
            out = agent.ask(q)
            show(out, time.perf_counter() - t0)
            while out.get("pending_action") is not None:
                oui = input("\nConfirmer l'enregistrement (oui/non) ? ").strip().lower().startswith("o")
                t0 = time.perf_counter()
                out = agent.confirmer(oui)
                show(out, time.perf_counter() - t0)
        else:
            show(mod.answer(q), time.perf_counter() - t0)


if __name__ == "__main__":
    main()
