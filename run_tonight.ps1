# Relance du 14/12 : niveau 0 avec le prompt aligné (v2), tokens par demande, fidélité.
# Lancer depuis le dossier du dépôt :  powershell -ExecutionPolicy Bypass -File .\run_tonight.ps1
$ErrorActionPreference = "Stop"
Start-Process powershell -ArgumentList '-NoExit','-ExecutionPolicy','Bypass','-File',"$PSScriptRoot\watch_progress.ps1"

# 1. Niveau 0 avec le même prompt système que le niveau 1 (3 runs, les deux modèles)
$env:OLLAMA_MODEL = "qwen2.5:7b"; py eval.py --level 0 --runs 3 --tag v2
$env:OLLAMA_MODEL = "qwen2.5:3b"; py eval.py --level 0 --runs 3 --tag v2

# 2. Tokens par demande : 1 run par niveau avec le 7b
$env:OLLAMA_MODEL = "qwen2.5:7b"
foreach ($n in 1..3) { py eval.py --level $n --runs 1 --tag tokens }

# 3. Fidélité des réponses déjà enregistrées (juge qwen2.5:7b)
py -m src.faithfulness --level 1 --model qwen2.5:7b@v2
py -m src.faithfulness --level 2 --model qwen2.5:7b@v3
py -m src.faithfulness --level 3 --model qwen2.5:7b@v3

Write-Host "Termine. Pense a : git add -A ; git commit ; git push" -ForegroundColor Green
