# Компиляция LaTeX-презентации из папки "Латех презентация".
#
# Использование (из корня проекта):
#     powershell -ExecutionPolicy Bypass -File scripts\build_presentation.ps1
#
# Скрипт компилирует presentation.tex через pdflatex (два прохода) внутри
# подпапки build, поэтому служебные .aux/.log/.nav/.toc не засоряют основную
# папку. В итоге рядом с исходником лежит только presentation.pdf.

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$root = Split-Path -Parent $PSScriptRoot
$srcDir = Join-Path $root "Латех презентация"
$build = Join-Path $srcDir "build"

# исходник: presentation.tex, иначе файл "тех" (без расширения)
$source = $null
foreach ($candidate in @("presentation.tex", "тех")) {
    $path = Join-Path $srcDir $candidate
    if (Test-Path -LiteralPath $path) { $source = $path; break }
}
if (-not $source) { throw "Не найден исходник .tex в '$srcDir'" }

New-Item -ItemType Directory -Force -Path $build | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $build "reports\figures") | Out-Null
Copy-Item -LiteralPath $source -Destination (Join-Path $build "presentation.tex") -Force

# фигуры из reports/figures (нужны только слайдам с \includegraphics)
$figures = Join-Path $root "reports\figures"
if (Test-Path -LiteralPath $figures) {
    Copy-Item -Path (Join-Path $figures "*.png") -Destination (Join-Path $build "reports\figures") -Force
}

$origin = Get-Location
Set-Location -LiteralPath $build
try {
    foreach ($pass in 1..2) {
        Write-Host "pdflatex, проход $pass..."
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"  # pdflatex пишет служебные сообщения в stderr
        & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error presentation.tex 2>&1 |
            Out-File -FilePath "presentation.run.log" -Encoding utf8
        $code = $LASTEXITCODE
        $ErrorActionPreference = $prevPref
        if ($code -ne 0) {
            Write-Host "Ошибка компиляции: см. build\presentation.log" -ForegroundColor Red
            Set-Location -LiteralPath $origin
            exit 1
        }
    }
} finally {
    Set-Location -LiteralPath $origin
}

$pdf = Join-Path $build "presentation.pdf"
if (-not (Test-Path -LiteralPath $pdf)) { throw "pdflatex не создал PDF" }
Copy-Item -LiteralPath $pdf -Destination (Join-Path $srcDir "presentation.pdf") -Force

# чистим служебные файлы build, оставляя PDF и лог
Get-ChildItem -LiteralPath $build -File |
    Where-Object { $_.Name -ne "presentation.pdf" -and $_.Name -ne "presentation.log" } |
    Remove-Item -Force
Remove-Item -LiteralPath (Join-Path $build "reports") -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "Готово: $srcDir\presentation.pdf"
