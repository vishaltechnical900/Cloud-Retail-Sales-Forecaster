$ErrorActionPreference = "Stop"

# Run this script from the Cloud_Retail_Sales_Forecaster project root.
$ProjectRoot = Get-Location
$Requirements = Join-Path $ProjectRoot "lambda_requirements.txt"
$Handler = Join-Path $ProjectRoot "src\lambda_function.py"
$PackageDir = Join-Path $ProjectRoot "lambda_package"
$ZipPath = Join-Path $ProjectRoot "lambda_deployment.zip"

if (!(Test-Path $Requirements)) {
    throw "lambda_requirements.txt not found in project root."
}
if (!(Test-Path $Handler)) {
    throw "src\lambda_function.py not found. Save your Lambda code there first."
}

if (Test-Path $PackageDir) {
    Remove-Item $PackageDir -Recurse -Force
}
if (Test-Path $ZipPath) {
    Remove-Item $ZipPath -Force
}
New-Item -ItemType Directory -Path $PackageDir | Out-Null

Write-Host "Installing Python 3.13 Linux x86_64 packages..."
python -m pip install `
    --target $PackageDir `
    --platform manylinux_2_28_x86_64 `
    --python-version 3.13 `
    --implementation cp `
    --abi cp313 `
    --only-binary=:all: `
    --no-compile `
    -r $Requirements

if ($LASTEXITCODE -ne 0) {
    throw "Package installation failed. Check the pip error above."
}

Copy-Item $Handler (Join-Path $PackageDir "lambda_function.py")

Write-Host "Creating Lambda deployment ZIP..."
Compress-Archive -Path (Join-Path $PackageDir "*") -DestinationPath $ZipPath -CompressionLevel Optimal

Write-Host ""
Write-Host "SUCCESS: $ZipPath"
Write-Host "Upload this ZIP to Lambda. Handler must be lambda_function.lambda_handler."
