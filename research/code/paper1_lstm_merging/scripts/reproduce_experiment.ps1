[CmdletBinding()]
param(
    [ValidateSet('prepare','train','evaluate','generate','verify','test','results','all')][string]$Stage = 'verify',
    [string]$Python = 'python',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$Project = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:TF_DETERMINISTIC_OPS = '1'
$env:TF_ENABLE_ONEDNN_OPTS = '0'
$env:TF_NUM_INTRAOP_THREADS = '1'
$env:TF_NUM_INTEROP_THREADS = '1'
$env:PYTHONHASHSEED = '42'
$env:PYTHONUNBUFFERED = '1'
function Invoke-Experiment([string[]]$Arguments) {
    & $Python -B @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Experiment command failed with exit code $LASTEXITCODE" }
}
Push-Location $Project
try {
    if ($DryRun) {
        Invoke-Experiment @('-m','autonomous_scenarios.training.train_models','--dry-run')
        return
    }
    $Stages = if ($Stage -eq 'all') { @('prepare','train','evaluate','generate','results','verify') } else { @($Stage) }
    foreach ($Item in $Stages) {
        switch ($Item) {
            'prepare' {
                if (!(Test-Path -LiteralPath 'data/raw/source_manifest.json')) {
                    Invoke-Experiment @('-m','autonomous_scenarios.preprocessing.download_us101','--output','data/raw')
                }
                if (!(Test-Path -LiteralPath 'data/processed/validation_report.json')) {
                    Invoke-Experiment @('-m','autonomous_scenarios.preprocessing.us101','--source','data/raw','--output','data/processed')
                }
                Invoke-Experiment @('-m','autonomous_scenarios.preprocessing.validate_dataset','--source','data/raw','--dataset','data/processed')
                Invoke-Experiment @('-m','autonomous_scenarios.training.dataset')
            }
            'train' {
                Write-Host 'Keep AC power connected and disable sleep manually. Closing this terminal interrupts the active fit. Completed verified fits are skipped on restart; interrupted fits restart from fresh weights.'
                Invoke-Experiment @('-m','autonomous_scenarios.training.train_models')
            }
            'evaluate' { Invoke-Experiment @('-m','autonomous_scenarios.evaluation.evaluate_models') }
            'generate' { Invoke-Experiment @('-m','autonomous_scenarios.generation.generate_scenarios') }
            'results' { Invoke-Experiment @('-m','autonomous_scenarios.evaluation.export_results') }
            'verify' { Invoke-Experiment @('-m','autonomous_scenarios.training.train_models','--verify') }
            'test' { Invoke-Experiment @('-m','unittest','discover','-s','tests','-v') }
        }
    }
} finally { Pop-Location }
