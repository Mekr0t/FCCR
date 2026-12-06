<#
.SYNOPSIS
  Deploy the public demo (issue #13) to Azure Container Apps, set its Hugging Face read token, check it, take it down.

.DESCRIPTION
  Same image as the Hugging Face Space (demo/prepare_space.py stages the build context, so DEMO_TRUST_PROXY=1 is set),
  built with local Docker and pushed to Azure Container Registry (ACR Tasks are not allowed on Azure for Students).
  The image holds no data and, by default, no model: at start-up the container downloads the model and the text-free
  assets from Hugging Face (private dataset repo via DEMO_DATA_REPO + secret HF_TOKEN), as on the Space.

    .\demo\deploy_azure.ps1 -Action deploy -DataRepo <user>/fccr-demo-data [-FeedbackUrl https://...]
    .\demo\deploy_azure.ps1 -Action token      # run it yourself: prompts for the HF read token (hidden input)
    .\demo\deploy_azure.ps1 -Action status
    .\demo\deploy_azure.ps1 -Action check      # 422, rate limit (429), headers, logs without query text or IPs
    .\demo\deploy_azure.ps1 -Action down       # deletes the whole resource group (asks first)

  Needs the Azure CLI, logged in (`az login`). Works with Windows PowerShell 5.1 and PowerShell 7.
#>
[CmdletBinding()]
param(
    [ValidateSet('deploy', 'token', 'status', 'check', 'down')]
    [string]$Action = 'deploy',
    [string]$DataRepo = '',
    [string]$FeedbackUrl = '',
    # Azure for Students allows only a few regions (see `az policy assignment list`)
    [string]$Location = 'germanywestcentral',
    [string]$ResourceGroup = 'fccr-demo-rg',
    [string]$App = 'fccr-demo',
    [string]$Environment = 'fccr-demo-env',
    [string]$Identity = 'fccr-demo-pull',
    # globally unique; default: fccrdemo + first 8 hex digits of the subscription id
    [string]$Registry = '',
    [string]$Tag = (Get-Date -Format 'yyyyMMdd-HHmm'),
    [double]$Cpu = 3.0,
    [string]$Memory = '6Gi',
    # bake the model (~2.2 GB) into the image; off by default so the push from a home connection stays small
    # (the container then downloads the model from Hugging Face at start-up, inside Azure's network)
    [switch]$PreloadModel,
    # build with ACR Tasks instead of local Docker (not allowed on Azure for Students)
    [switch]$CloudBuild,
    [switch]$Yes
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Image = 'fccr-demo'

function Invoke-Az {
    # az writes warnings to stderr; in Windows PowerShell that must not stop the script, only the exit code counts
    $ErrorActionPreference = 'Continue'
    $out = & az @args --only-show-errors
    if ($LASTEXITCODE -ne 0) { throw "az $($args[0..1] -join ' ') failed (exit $LASTEXITCODE)" }
    return $out
}

function Test-Az {
    # true if the az command succeeds (used for "does it exist" checks; its output is discarded)
    $ErrorActionPreference = 'Continue'
    & az @args --only-show-errors *> $null
    return ($LASTEXITCODE -eq 0)
}

function Get-RegistryName {
    if ($Registry) { return $Registry }
    $sub = (Invoke-Az account show --query id -o tsv).Trim()
    return 'fccrdemo' + ($sub -replace '-', '').Substring(0, 8)
}

function Write-Utf8NoBom([string]$Path, [string]$Text) {
    [IO.File]::WriteAllText($Path, $Text, (New-Object Text.UTF8Encoding $false))
}

function Get-Fqdn {
    return (Invoke-Az containerapp show -n $App -g $ResourceGroup --query properties.configuration.ingress.fqdn -o tsv).Trim()
}

function Restart-ActiveRevision {
    # Express environments refuse `revision restart` (and this CLI has no `containerapp stop/start`): changing an
    # env var rolls out a new revision, which also reads the current secrets
    $stamp = Get-Date -Format 'yyyyMMddHHmmss'
    Invoke-Az containerapp update -n $App -g $ResourceGroup --set-env-vars "DEMO_RESTARTED_AT=$stamp" -o none
    Write-Host "restarted $App (new revision, DEMO_RESTARTED_AT=$stamp)"
}

function Get-PythonExe {
    foreach ($p in @((Join-Path $RepoRoot '.venv\Scripts\python.exe'), 'python', 'py')) {
        if (Get-Command $p -ErrorAction SilentlyContinue) { return $p }
    }
    throw 'Python not found (needed for demo/prepare_space.py, stdlib only)'
}

function Invoke-Deploy {
    if (-not $DataRepo) { throw '-DataRepo <user>/fccr-demo-data is required' }
    $acr = Get-RegistryName
    Write-Host "== region $Location, group $ResourceGroup, registry $acr, image ${Image}:$Tag"

    Invoke-Az extension add -n containerapp --upgrade | Out-Null
    foreach ($ns in 'Microsoft.App', 'Microsoft.ContainerRegistry', 'Microsoft.OperationalInsights', 'Microsoft.ManagedIdentity') {
        Invoke-Az provider register -n $ns --wait | Out-Null
    }
    Invoke-Az group create -n $ResourceGroup -l $Location -o none
    if (-not (Test-Az acr show -n $acr -g $ResourceGroup)) {
        Invoke-Az acr create -n $acr -g $ResourceGroup -l $Location --sku Basic --admin-enabled false -o none
    }

    # build context = the same clean folder as for the HF Space (no node_modules, dist, caches or data)
    $ctx = Join-Path ([IO.Path]::GetTempPath()) "fccr-demo-build-$Tag"
    if (Test-Path $ctx) { Remove-Item -Recurse -Force $ctx }
    $py = Get-PythonExe
    & $py (Join-Path $RepoRoot 'demo\prepare_space.py') --out $ctx
    if ($LASTEXITCODE -ne 0) { throw 'prepare_space.py failed' }
    $imageRef = "$acr.azurecr.io/${Image}:$Tag"
    $preload = if ($PreloadModel) { '1' } else { '0' }
    try {
        if ($CloudBuild) {
            # ACR Tasks; refused on Azure for Students (TasksOperationsNotAllowed)
            Write-Host "== building in Azure Container Registry (PRELOAD_MODEL=$preload)"
            Invoke-Az acr build -r $acr -g $ResourceGroup -t "${Image}:$Tag" --build-arg "PRELOAD_MODEL=$preload" -f (Join-Path $ctx 'Dockerfile') $ctx | Out-Host
        } else {
            Write-Host "== building locally with Docker (PRELOAD_MODEL=$preload) and pushing to $acr"
            $ErrorActionPreference = 'Continue'
            & docker build --build-arg "PRELOAD_MODEL=$preload" -f (Join-Path $ctx 'Dockerfile') -t $imageRef $ctx
            if ($LASTEXITCODE -ne 0) { throw 'docker build failed' }
            Invoke-Az acr login -n $acr | Out-Host
            & docker push $imageRef
            if ($LASTEXITCODE -ne 0) { throw 'docker push failed' }
            $ErrorActionPreference = 'Stop'
        }
    } finally {
        Remove-Item -Recurse -Force $ctx
    }

    if (Test-Az containerapp show -n $App -g $ResourceGroup) {
        Write-Host '== app exists: switching it to the new image'
        Invoke-Az containerapp update -n $App -g $ResourceGroup --image $imageRef -o none
        Write-Host "deployed $imageRef to https://$(Get-Fqdn)"
        return
    }

    # pull identity with AcrPull on the registry (no registry passwords anywhere)
    if (-not (Test-Az identity show -n $Identity -g $ResourceGroup)) {
        Invoke-Az identity create -n $Identity -g $ResourceGroup -l $Location -o none
    }
    $idJson = Invoke-Az identity show -n $Identity -g $ResourceGroup -o json | Out-String | ConvertFrom-Json
    $acrId = (Invoke-Az acr show -n $acr -g $ResourceGroup --query id -o tsv).Trim()
    # (no parentheses in --query: az.cmd passes the arguments through cmd.exe, which breaks on them)
    # filter by principalId instead of --assignee, which needs a Graph lookup (fails for a just-created identity)
    $existing = @(Invoke-Az role assignment list --scope $acrId --role AcrPull --query "[?principalId=='$($idJson.principalId)'].id" -o tsv)
    if (-not ($existing | Where-Object { $_ })) {
        Invoke-Az role assignment create --assignee-object-id $idJson.principalId --assignee-principal-type ServicePrincipal `
            --role AcrPull --scope $acrId -o none
        Write-Host 'waiting 60 s for the role assignment to propagate'
        Start-Sleep -Seconds 60
    }

    if (-not (Test-Az containerapp env show -n $Environment -g $ResourceGroup)) {
        Write-Host '== creating the Container Apps environment (a few minutes)'
        Invoke-Az containerapp env create -n $Environment -g $ResourceGroup -l $Location -o none
    }
    $envJson = Invoke-Az containerapp env show -n $Environment -g $ResourceGroup -o json | Out-String | ConvertFrom-Json
    $wp = ''
    if ($envJson.properties.workloadProfiles) { $wp = "  workloadProfileName: Consumption`n" }

    $feedback = ''
    if ($FeedbackUrl) { $feedback = "          - name: FEEDBACK_URL`n            value: `"$FeedbackUrl`"`n" }
    # The server opens port 7860 only after it has downloaded the assets and loaded the model, so the startup probe
    # allows up to 60 + 10 x 60 s. The HF token is a placeholder until `-Action token` sets it.
    $yaml = @"
location: $Location
identity:
  type: UserAssigned
  userAssignedIdentities:
    "$($idJson.id)": {}
properties:
  managedEnvironmentId: $($envJson.id)
$wp  configuration:
    activeRevisionsMode: Single
    ingress:
      external: true
      targetPort: 7860
      transport: auto
      allowInsecure: false
    registries:
      - server: $acr.azurecr.io
        identity: $($idJson.id)
    secrets:
      - name: hf-token
        value: not-set-yet
  template:
    containers:
      - name: $App
        image: $imageRef
        resources:
          cpu: $Cpu
          memory: $Memory
        env:
          - name: DEMO_DATA_REPO
            value: "$DataRepo"
          - name: HF_TOKEN
            secretRef: hf-token
          - name: DEMO_TRUST_PROXY
            value: "1"
$feedback        probes:
          - type: Startup
            tcpSocket:
              port: 7860
            initialDelaySeconds: 60
            periodSeconds: 60
            timeoutSeconds: 5
            failureThreshold: 10
          - type: Readiness
            httpGet:
              path: /api/health
              port: 7860
            periodSeconds: 15
            timeoutSeconds: 5
            failureThreshold: 3
          - type: Liveness
            tcpSocket:
              port: 7860
            periodSeconds: 30
            timeoutSeconds: 5
            failureThreshold: 3
    scale:
      minReplicas: 1
      maxReplicas: 1
"@
    $yamlPath = Join-Path ([IO.Path]::GetTempPath()) "fccr-demo-app-$Tag.yaml"
    Write-Utf8NoBom $yamlPath $yaml
    try {
        Write-Host '== creating the container app'
        Invoke-Az containerapp create -n $App -g $ResourceGroup --yaml $yamlPath -o none
    } finally {
        Remove-Item -Force $yamlPath
    }
    Write-Host "created https://$(Get-Fqdn)"
    Write-Host 'next: run `.\demo\deploy_azure.ps1 -Action token` yourself to set the HF read token (the app cannot start without it)'
}

function Set-HfToken {
    Write-Host "Fine-grained HF token with READ access to the dataset repo only (not your login token)."
    $sec = Read-Host -AsSecureString 'HF read token'
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
    try {
        $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
        if ($plain.Length -lt 8) { throw 'empty or too short token' }
        Invoke-Az containerapp secret set -n $App -g $ResourceGroup --secrets "hf-token=$plain" -o none
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        $plain = $null
    }
    Write-Host 'secret hf-token set'
    Restart-ActiveRevision
    Write-Host 'the first start downloads the assets (about 0.6 GB) and loads the model: allow 3-5 minutes, then -Action status'
}

function Show-Status {
    Invoke-Az containerapp revision list -n $App -g $ResourceGroup `
        --query "[].{revision:name, active:properties.active, running:properties.runningState, health:properties.healthState, replicas:properties.replicas}" -o table | Out-Host
    $fqdn = Get-Fqdn
    Write-Host "URL: https://$fqdn"
    try {
        $r = Invoke-WebRequest "https://$fqdn/api/health" -UseBasicParsing -TimeoutSec 20
        Write-Host "health: $($r.StatusCode) $(($r.Content | ConvertFrom-Json).n) fact-checks"
    } catch {
        Write-Host "health: not ready ($($_.Exception.Message))"
    }
}

function Get-StatusCode([string]$Url) {
    try { return (Invoke-WebRequest $Url -UseBasicParsing -TimeoutSec 60).StatusCode }
    catch { if ($_.Exception.Response) { return [int]$_.Exception.Response.StatusCode } return -1 }
}

function Invoke-Check {
    $base = "https://$(Get-Fqdn)"
    $ok = $true
    $page = Get-StatusCode "$base/"
    Write-Host "page /: $page"; if ($page -ne 200) { $ok = $false }

    $short = Get-StatusCode "$base/api/search?q=ab"
    Write-Host "short query: $short (expected 422)"; if ($short -ne 422) { $ok = $false }

    $r = Invoke-WebRequest "$base/api/search?q=vaccines+cause+autism" -UseBasicParsing -TimeoutSec 60
    $n = @(($r.Content | ConvertFrom-Json).results).Count
    Write-Host "search: $($r.StatusCode), $n results"
    foreach ($h in 'Content-Security-Policy', 'X-Content-Type-Options', 'Referrer-Policy') {
        $present = [bool]$r.Headers[$h]
        Write-Host "header ${h}: $present"; if (-not $present) { $ok = $false }
    }

    $codes = 1..25 | ForEach-Object { Get-StatusCode "$base/api/search?q=test+claim+$_" }
    $n429 = @($codes | Where-Object { $_ -eq 429 }).Count
    Write-Host "25 quick searches: $(($codes | Group-Object | ForEach-Object { "$($_.Name) x$($_.Count)" }) -join ', ')"
    if ($n429 -eq 0) { $ok = $false; Write-Host 'NO 429: the rate limit does not see the client address; do not share the link yet' }

    # logs must hold no query text and no IP addresses (only counts are printed here)
    # --format json: the text format crashes az on Windows when the log has progress bars (charmap), and az runs Python
    # in isolated mode, so PYTHONIOENCODING does not help there. 0.0.0.0 is uvicorn's bind address, not a client.
    $logs = (Invoke-Az containerapp logs show -n $App -g $ResourceGroup --tail 300 --format json) | Out-String
    $q = ([regex]::Matches($logs, 'test claim|test\+claim|vaccines')).Count
    $ip = @([regex]::Matches($logs, '\b\d{1,3}(\.\d{1,3}){3}\b') | Where-Object { $_.Value -ne '0.0.0.0' }).Count
    Write-Host "log entries checked: $(([regex]::Matches($logs, '"TimeStamp"')).Count); query-text matches: $q; IPv4-like strings (excluding 0.0.0.0): $ip"
    if ($q -gt 0 -or $ip -gt 0) { $ok = $false }

    if ($ok) { Write-Host "ALL CHECKS PASSED: $base" } else { Write-Host 'SOME CHECKS FAILED (see above)'; exit 1 }
}

function Invoke-Down {
    if (-not $Yes) {
        $a = Read-Host "Delete resource group '$ResourceGroup' with the app, registry and logs? Type the group name"
        if ($a -ne $ResourceGroup) { Write-Host 'aborted'; return }
    }
    Invoke-Az group delete -n $ResourceGroup --yes -o none
    Write-Host "deleted $ResourceGroup. Also: delete the HF dataset repo, revoke the HF read token, note the date in issue #13."
}

switch ($Action) {
    'deploy' { Invoke-Deploy }
    'token'  { Set-HfToken }
    'status' { Show-Status }
    'check'  { Invoke-Check }
    'down'   { Invoke-Down }
}
