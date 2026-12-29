param([string]$New = "")
$ErrorActionPreference = "Stop"
$compose = "docker-compose.bluegreen.yml"

$cur = "blue"
if (Test-Path deploy/ACTIVE) { $cur = (Get-Content deploy/ACTIVE).Trim() }
if (-not $New) { if ($cur -eq "blue") { $New = "green" } else { $New = "blue" } }
if ($New -ne "blue" -and $New -ne "green") { throw "Usage: deploy_bluegreen.ps1 [blue|green]" }

Write-Host "Actif : $cur -> nouveau : $New"

# 1. Mettre le modèle dans la couleur cible
New-Item -ItemType Directory -Force "models/$New" | Out-Null
Copy-Item models/best.pt "models/$New/best.pt" -Force

# 2. Démarrer la nouvelle couleur
docker compose -f $compose up -d --build --force-recreate "backend-$New"

# 3. Attendre que /health soit OK (max 90 s)
$ok = $false
for ($i = 0; $i -lt 45; $i++) {
    $id = docker compose -f $compose ps -q "backend-$New"
    $status = docker inspect --format "{{.State.Health.Status}}" $id
    if ($status -eq "healthy") { $ok = $true; break }
    Start-Sleep -Seconds 2
}
if (-not $ok) {
    Write-Host "Health KO : pas de bascule, $cur reste actif"
    exit 1
}

# 4. Basculer Nginx vers la nouvelle couleur
$conf = "deploy/nginx/active.conf"
(Get-Content $conf -Raw) -replace "backend-(blue|green):8000", "backend-${New}:8000" | Set-Content $conf -NoNewline
docker compose -f $compose up -d proxy
Start-Sleep -Seconds 2
docker compose -f $compose exec -T proxy nginx -s reload
if ($LASTEXITCODE -ne 0) {
    Write-Host "Nginx KO : bascule non confirmee, voir les logs du proxy"
    exit 1
}
Set-Content deploy/ACTIVE $New

Write-Host "Actif : $New. Retour arrière : .\scripts\deploy_bluegreen.ps1 $cur"
