param(
    [string]$ProjectRoot = "c:\Users\DELL\Downloads\GCI_Final_project"
)

$notebookDir = Join-Path $ProjectRoot "notebook"
$notebooks = @{
    "v1" = Join-Path $notebookDir "E_commerce.ipynb"
    "v2" = Join-Path $notebookDir "E_commerce_v2.ipynb"
}

$mimeExt = @{
    "image/png"     = ".png"
    "image/jpeg"    = ".jpg"
    "image/jpg"     = ".jpg"
    "image/svg+xml" = ".svg"
    "image/gif"     = ".gif"
}

function Sanitize([string]$text, [int]$maxLen = 50) {
    $t = $text -replace '[^\w\s-]', ''
    $t = $t -replace '[\s_]+', '_'
    $t = $t.Trim('_')
    if ($t.Length -gt $maxLen) { $t = $t.Substring(0, $maxLen) }
    return $t
}

$totalSaved = 0

foreach ($version in $notebooks.Keys | Sort-Object) {
    $nbPath = $notebooks[$version]
    if (-not (Test-Path $nbPath)) {
        Write-Host "[SKIP] Not found: $nbPath"
        continue
    }

    $outDir = Join-Path $notebookDir "images\$version"
    if (-not (Test-Path $outDir)) {
        New-Item -ItemType Directory -Path $outDir -Force | Out-Null
    }

    Write-Host ""
    Write-Host "── $([System.IO.Path]::GetFileName($nbPath)) → images/$version/"

    $nb = Get-Content $nbPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $cells = $nb.cells
    $imgCounter = 0

    for ($ci = 0; $ci -lt $cells.Count; $ci++) {
        $cell = $cells[$ci]
        $outputs = $cell.outputs
        if (-not $outputs) { continue }

        foreach ($output in $outputs) {
            $data = $output.data
            if (-not $data) { continue }

            foreach ($mime in $mimeExt.Keys) {
                $ext = $mimeExt[$mime]
                $content = $data.$mime
                if (-not $content) { continue }

                $imgCounter++
                $titleHint = ""

                # Try to get title from cell source
                $src = $cell.source
                if ($src -is [System.Array]) { $src = $src -join "" }
                $titleMatch = [regex]::Match($src, '(?:plt\.title|suptitle|fig\.suptitle)\s*\(\s*[''"]([^''"]+)[''"]')
                if ($titleMatch.Success) {
                    $titleHint = "_" + (Sanitize $titleMatch.Groups[1].Value)
                }

                $fname = "image_{0:D2}_cell_{1}{2}{3}" -f $imgCounter, ($ci + 1), $titleHint, $ext
                $outPath = Join-Path $outDir $fname

                # Decode base64 and save
                $raw = if ($content -is [System.Array]) { $content -join "" } else { $content }
                try {
                    $bytes = [Convert]::FromBase64String($raw)
                    [System.IO.File]::WriteAllBytes($outPath, $bytes)
                    $rel = $outPath.Replace($ProjectRoot + "\", "")
                    Write-Host "  Saved: $rel  ($([math]::Round($bytes.Length/1KB, 1)) KB)"
                    $totalSaved++
                }
                catch {
                    Write-Host "  [WARN] Could not decode $fname : $_"
                }
            }
        }
    }

    Write-Host "   $imgCounter image(s) extracted from $([System.IO.Path]::GetFileName($nbPath))"
}

Write-Host ""
Write-Host "Done - $totalSaved image(s) total saved to notebook/images/"
