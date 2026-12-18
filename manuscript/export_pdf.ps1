$docx = (Resolve-Path 'manuscript\PCOS_evidence_grounded_uncertainty_aware_manuscript.docx').Path
$pdf = Join-Path (Split-Path $docx) 'PCOS_evidence_grounded_uncertainty_aware_manuscript.pdf'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $document = $word.Documents.Open($docx, $false, $true)
    $document.ExportAsFixedFormat($pdf, 17, $false, 0, 0, 1, 9999, 0, $true, $true, 1, $true, $true, $false)
    $document.Close($false)
} finally {
    $word.Quit()
}
if (-not (Test-Path -LiteralPath $pdf)) { throw "Word did not create PDF: $pdf" }
Write-Output $pdf
$ErrorActionPreference = 'Stop'
