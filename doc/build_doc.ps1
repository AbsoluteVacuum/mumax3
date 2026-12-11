# This script builds the mumax3 documentation website (index, API, examples and download pages) on Windows.
# It is the Windows equivalent of `make fast` (default) and `make html` (-RUN_EXAMPLES) in this directory.
#
# Requirements: Go, gcc (e.g. w64devkit) and the CUDA toolkit. The default fast build does not use the GPU,
# but doc.exe still loads nvcuda.dll at startup, so an NVIDIA driver must be installed.
#
# Example usage (from any directory):
#   ./build_doc.ps1                                 # fast: examples shown but not run
#   ./build_doc.ps1 -CUDA_VERSION 12.9              # link against a specific installed CUDA version
#   ./build_doc.ps1 -RUN_EXAMPLES                   # full: run examples and include their output (needs GPU)
#   ./build_doc.ps1 -RUN_EXAMPLES -FORCED -CLEAN    # full rebuild from scratch
#   ./build_doc.ps1 -API_ONLY -CLEAN                # only API (as index.html) + examples, e.g. for GitHub Pages

param ( # Optional arguments
    [String]$CUDA_VERSION, # CUDA version to link against, e.g. "12.9". Default: the version $env:CUDA_PATH points to.
    [String]$BUILDDIR = "build", # Output directory, relative to the doc directory.
    [switch]$RUN_EXAMPLES, # Run the examples and show their output (like `make html`). Needs an NVIDIA GPU; installs the mumax3 executables to GOPATH/bin.
    [switch]$FORCED, # With -RUN_EXAMPLES: re-run examples even if their output already exists in $BUILDDIR.
    [switch]$CLEAN, # Remove $BUILDDIR and doc.exe before building (like `make clean`).
    [switch]$API_ONLY # Only keep the API page (as index.html) and the examples page, e.g. to host on GitHub Pages.
)

$ErrorActionPreference = "Stop"

$env:Path += ";C:\your-path-to\go\bin;C:\CUDA;C:\your-path-to\tdm\bin" 
$env:GOPATH = "C:\your-path-to\go" 
$env:CGO_ENABLED = "1"
go env -u GO111MODULE 

function Check-Exit($what) { # Native commands don't throw on failure, so check their exit code
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

# Find the CUDA toolkit. Like deploy_windows.ps1, a specific version is found through the
# system-wide environment variable CUDA_PATH_V12_9 (or similar) set by the NVIDIA installer.
if ($CUDA_VERSION) {
    $v = [Version]::Parse($CUDA_VERSION)
    $CUDA_ENV_VAR_NAME = "CUDA_PATH_V$($v.Major)_$($v.Minor)"
    $CUDA_HOME = [Environment]::GetEnvironmentVariable($CUDA_ENV_VAR_NAME, "Machine")
} else {
    $CUDA_ENV_VAR_NAME = "CUDA_PATH"
    $CUDA_HOME = $env:CUDA_PATH
}
if ( -not $CUDA_HOME -or -not (Test-Path "$CUDA_HOME/include/cuda.h") ) {
    Write-Output "CUDA toolkit not found (environment variable $CUDA_ENV_VAR_NAME does not exist or does not point to a CUDA installation)"
    exit 1
}
Write-Output "Using CUDA at $CUDA_HOME"

foreach ($tool in "go", "gcc") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Output "$tool not found on PATH (see the 'Building from source' section of README.md)"
        exit 1
    }
}

# Overwrite the CGO flags to make sure that the doc generator is compiled against the specified CUDA version.
# cgo is needed because the generator imports the engine and cuda packages to read the API.
$env:CGO_ENABLED = "1" # Go silently disables cgo if it doesn't find a C compiler, so be explicit
$env:CGO_LDFLAGS = "-lcufft -lcurand -lcuda -L `"$CUDA_HOME/lib/x64`""
$env:CGO_CFLAGS = "-I `"$CUDA_HOME/include`" -w"
$env:Path = "$CUDA_HOME\bin;$env:Path" # cufft64_*.dll and curand64_*.dll are needed when doc.exe runs

Push-Location $PSScriptRoot # The doc generator uses paths relative to the doc directory
try {
    if ($CLEAN) {
        Remove-Item -ErrorAction Ignore -Recurse $BUILDDIR
        Remove-Item -ErrorAction Ignore doc.exe
    }

    # Build the doc generator
    go build -v
    Check-Exit "go build"

    $DOC_ARGS = "-examples", "-builddir", $BUILDDIR # -examples is always needed, otherwise examples.html stays empty
    if ($RUN_EXAMPLES) {
        # The examples call mumax3, mumax3-convert and mumax3-plot, so install them (like `make mumax3libs`).
        # This uses the committed *_wrapper.go files; recompile the kernels with deploy_windows.ps1 if needed.
        go install -v github.com/mumax/3/cmd/...
        Check-Exit "go install"
        $env:Path = "$(go env GOPATH)\bin;$env:Path"

        # Regenerate the GPU benchmark chart if gnuplot is available (like `make gpus`)
        if (Get-Command gnuplot -ErrorAction SilentlyContinue) {
            Push-Location ../bench
            gnuplot gpus.gplot
            $ok = $LASTEXITCODE -eq 0
            Pop-Location
            if ($ok) { Move-Item -Force ../bench/gpus.svg static/ }
        } else {
            Write-Output "gnuplot not found: keeping the existing static/gpus.svg (the hysteresis example needs gnuplot too)"
        }
        if ($FORCED) { $DOC_ARGS += "-forced" }
    } else {
        $DOC_ARGS += "-noexec"
        # doc.exe injects a <style> tag into static/gpus.svg every run; keep the committed file unchanged in fast mode
        $GPUS_SVG_BACKUP = Join-Path $env:TEMP "mumax3_doc_gpus.svg"
        Copy-Item static/gpus.svg $GPUS_SVG_BACKUP -Force
    }

    # Generate the website
    New-Item -ItemType Directory -Force $BUILDDIR | Out-Null
    ./doc.exe @DOC_ARGS
    Check-Exit "doc.exe"
    Copy-Item static/* $BUILDDIR -Force

    if ($API_ONLY) {
        # Keep only the API (as index.html) and examples pages; point links to the other pages at mumax.github.io
        Remove-Item "$BUILDDIR/index.html", "$BUILDDIR/download.html", "$BUILDDIR/header.html"
        # Old versions of the API/download pages (api3111.html, ...) are hosted on mumax.github.io: link there, don't ship copies
        $OLD_PAGES = (Get-ChildItem static/*.html).Name
        Remove-Item ($OLD_PAGES | ForEach-Object { "$BUILDDIR/$_" })
        Move-Item -Force "$BUILDDIR/api.html" "$BUILDDIR/index.html"
        foreach ($page in Get-ChildItem "$BUILDDIR/*.html") {
            $html = [IO.File]::ReadAllText($page.FullName) # .NET reads/writes UTF-8 (no BOM), unlike PowerShell 5.1's Get/Set-Content
            $html = $html.Replace('href="index.html">Home', 'href="https://mumax.github.io/">Home')
            $html = $html.Replace('href="download.html"', 'href="https://mumax.github.io/download.html"')
            $html = $html.Replace('href="api.html"', 'href="index.html"')
            $html = $html.Replace('href="http://mumax.github.io/api.html"', 'href="index.html"') # examples page links to the upstream API
            foreach ($old in $OLD_PAGES) { $html = $html.Replace("href=`"$old`"", "href=`"https://mumax.github.io/$old`"") }
            [IO.File]::WriteAllText($page.FullName, $html)
        }
    }

    # Copy the website to mumax3/docs (e.g. for GitHub Pages "deploy from /docs folder").
    # Empty it first so no stale files remain, but keep docs/.gitignore.
    Get-ChildItem ../docs -Exclude .gitignore -ErrorAction Ignore | Remove-Item -Recurse -Force
    New-Item -ItemType Directory -Force ../docs | Out-Null
    Copy-Item -Recurse -Force "$BUILDDIR/*" ../docs

    Write-Output "Documentation built: $(Resolve-Path ../docs/index.html)"
} finally {
    if ($GPUS_SVG_BACKUP) { Move-Item -Force $GPUS_SVG_BACKUP static/gpus.svg }
    Pop-Location
}
