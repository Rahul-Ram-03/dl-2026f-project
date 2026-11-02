New-Item -ItemType Directory -Force -Path src, utils, checkpoints, data, models | Out-Null

New-Item -ItemType File -Force -Path hyperparams-local.json, requirements-local.txt | Out-Null

python -m venv .venv

.\.venv\Scripts\Activate.ps1

if ([string]::IsNullOrEmpty($env:VIRTUAL_ENV)) {
    Write-Host "venv not activated"
} else {
    pip install -r requirements.txt
    Write-Host "Installed packages:"
    pip freeze
}