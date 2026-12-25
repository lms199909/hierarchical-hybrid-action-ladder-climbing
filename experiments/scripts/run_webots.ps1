# Launch one Webots/PPO run with explicit method, seed, protocol and run id.
# Usage (normal desktop terminal; Webots needs its normal temp directory):
#   .\scripts\run_webots.ps1 -Method main_cbam -Seed 0
#   .\scripts\run_webots.ps1 -Method 2_2 -Seed 1
param(
    [Parameter(Mandatory=$true)][int]$Seed,
    [string]$Method = 'mappo20_shared',
    [string]$RunId = '',
    [int]$EnvSeed = -1,
    [int]$NumTestEpisodes = 400,
    [int]$CheckpointInterval = 200,
    [int]$MaxEpisodes = 10000,
    [string]$CondaPrefix = 'D:\Annaconda\annaconda\envs\webots',
    [string]$RunRoot = '',
    [string]$ProjectPath = 'E:\humanoid-ladder-multimodal-fusion\code\core_project\project_Spatiotemporal_attention_mechanism',
    [string]$WebotsHome = 'D:\Webots2021a\Webots'
)
if ($EnvSeed -lt 0) { $EnvSeed = $Seed }
if ($RunId -eq '') { $RunId = "${Method}_seed${Seed}_$(Get-Date -Format 'yyyyMMdd_HHmmss')" }
$env:LADDER_SEED = "$Seed"
$env:LADDER_ENV_SEED = "$EnvSeed"
$env:LADDER_NUM_TEST_EPISODES = "$NumTestEpisodes"
$env:LADDER_CHECKPOINT_INTERVAL = "$CheckpointInterval"
$env:LADDER_MAX_EPISODES = "$MaxEpisodes"
$env:LADDER_METHOD = $Method
$env:LADDER_RUN_ID = $RunId
$env:LADDER_CONDA_PREFIX = $CondaPrefix
if ($RunRoot -ne '') { $env:LADDER_RUNS_DIR = $RunRoot }
$env:WEBOTS_HOME = $WebotsHome
$env:PYTHONPATH = "$WebotsHome\lib\controller\python37;$ProjectPath"
$webots = Join-Path $WebotsHome 'msys64\mingw64\bin\webots.exe'
$world = Join-Path $ProjectPath 'worlds\jiu_jia_zhua3.wbt'
Write-Host "LADDER_METHOD=$Method LADDER_RUN_ID=$RunId LADDER_SEED=$Seed LADDER_ENV_SEED=$EnvSeed tests=$NumTestEpisodes ckpt=$CheckpointInterval max_episodes=$MaxEpisodes"
Write-Host "World=$world"
& $webots --batch --mode=fast --stdout --stderr $world
