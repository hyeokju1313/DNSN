$ErrorActionPreference='Stop'
$runRoot=Join-Path $PSScriptRoot 'runs\reproduction'
if (-not (Test-Path -LiteralPath $runRoot)) {throw 'No main run has been started.'}
[DateTimeOffset]::Now.ToString('o') | Set-Content -LiteralPath (Join-Path $runRoot 'STOP_REQUEST') -Encoding utf8
Write-Output 'Stop requested. Neural training/evaluation saves at the next batch boundary; CatBoost finishes its current bounded fit.'
