# Relance du 14/12 : niveau 0 avec le prompt aligné (v2), tokens par demande, fidélité.
# Lancer depuis le dossier du dépôt :  powershell -ExecutionPolicy Bypass -File .\run_tonight.ps1
# "Continue" et non "Stop" : sous Windows PowerShell 5.1, un simple avertissement
# Python sur stderr devient une erreur bloquante et le script s'arretait sans rien lancer.
# On verifie plutot le code de sortie de chaque commande.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
Start-Process powershell -ArgumentList '-NoExit','-ExecutionPolicy','Bypass','-File',"$PSScriptRoot\watch_progress.ps1"

function Invoke-Step {
    py @args
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Echec (code $LASTEXITCODE) : py $args" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

# 1. Niveau 0 avec le même prompt système que le niveau 1 (3 runs, les deux modèles)
$env:OLLAMA_MODEL = "qwen2.5:7b"; Invoke-Step eval.py --level 0 --runs 3 --tag v2
$env:OLLAMA_MODEL = "qwen2.5:3b"; Invoke-Step eval.py --level 0 --runs 3 --tag v2

# 2. Tokens par demande : 1 run par niveau avec le 7b
$env:OLLAMA_MODEL = "qwen2.5:7b"
foreach ($n in 1..3) { Invoke-Step eval.py --level $n --runs 1 --tag tokens }

# 3. Fidélité des réponses déjà enregistrées (juge qwen2.5:7b)
Invoke-Step -m src.faithfulness --level 1 --model qwen2.5:7b@v2
Invoke-Step -m src.faithfulness --level 2 --model qwen2.5:7b@v3
Invoke-Step -m src.faithfulness --level 3 --model qwen2.5:7b@v3

Write-Host "Termine. Pense a : git add -A ; git commit ; git push" -ForegroundColor Green
