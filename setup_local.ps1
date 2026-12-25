param(
    [switch]$CpuOnly,
    [string]$CudaTag = "cu128"
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "=== SETUP LOCAL ENVIRONMENT: WHEAT PLANT DISEASES ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[1/5] Tạo môi trường ảo .venv ..." -ForegroundColor Yellow
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[1/5] Đã có sẵn .venv, bỏ qua bước tạo mới." -ForegroundColor Green
}

$VenvPy = ".\.venv\Scripts\python.exe"

Write-Host "[2/5] Cập nhật pip ..." -ForegroundColor Yellow
& $VenvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($CpuOnly) {
    $TorchIndex = "https://download.pytorch.org/whl/cpu"
    Write-Host "[3/5] Cài đặt PyTorch CPU ($TorchIndex) ..." -ForegroundColor Yellow
} else {
    $TorchIndex = "https://download.pytorch.org/whl/$CudaTag"
    Write-Host "[3/5] Cài đặt PyTorch GPU ($TorchIndex) ..." -ForegroundColor Yellow
}
& $VenvPy -m pip install torch torchvision --index-url $TorchIndex
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[4/5] Cài đặt thư viện trong requirements.txt ..." -ForegroundColor Yellow
& $VenvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[5/5] Đăng ký Jupyter kernel (wheat-ml) & Kiểm tra môi trường ..." -ForegroundColor Yellow
& $VenvPy -m ipykernel install --user --name wheat-ml --display-name "Python (wheat-ml)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Cảnh báo: Không đăng ký được Jupyter kernel (không ảnh hưởng chạy CLI)." -ForegroundColor DarkYellow
}

& $VenvPy -m src.check_env --strict
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n[DONE] Môi trường .venv đã sẵn sàng!" -ForegroundColor Green
Write-Host "Chạy toàn bộ GĐ 1 -> GĐ 3 từ đầu bằng lệnh:" -ForegroundColor Cyan
Write-Host "  .\.venv\Scripts\python.exe run_pipeline.py --stage all --fresh" -ForegroundColor White
