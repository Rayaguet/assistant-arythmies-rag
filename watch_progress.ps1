# Affiche en direct l'avancement de eval.py (lit progress.json toutes les 2 secondes).
# Lancer depuis le dossier du dépôt :  powershell -NoExit -File .\watch_progress.ps1
$path = Join-Path $PSScriptRoot "progress.json"
$Host.UI.RawUI.WindowTitle = "Suivi de l'evaluation"
while ($true) {
    Clear-Host
    Write-Host "=== Suivi de l'evaluation (Ctrl+C pour fermer) ===`n"
    if (Test-Path $path) {
        try {
            $p = Get-Content $path -Raw -Encoding UTF8 | ConvertFrom-Json
            $pct = [math]::Floor(100 * $p.fait / $p.total)
            $n = [math]::Floor(40 * $p.fait / $p.total)
            $bar = ("#" * $n) + ("-" * (40 - $n))
            Write-Host ("Niveau {0}   modele {1}   run {2}/{3}" -f $p.niveau, $p.modele, $p.run, $p.runs)
            Write-Host ("[{0}] {1}/{2}  ({3} %)" -f $bar, $p.fait, $p.total, $pct) -ForegroundColor Green
            Write-Host ("Dernier cas : {0}   mise a jour : {1}" -f $p.dernier_cas, $p.maj)
        } catch { Write-Host "Lecture en cours..." }
    } else {
        Write-Host "En attente du prochain lancement de eval.py..."
    }
    Start-Sleep -Seconds 2
}
