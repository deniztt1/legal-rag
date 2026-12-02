# OCR page images with the OCR engine built into Windows (no install needed).
# Windows PowerShell 5.1 only (needs WinRT). Called by train/ocr_books.py.
#
#   powershell -NoProfile -File train/ocr_windows.ps1 <png folder> [lang=tr]
#
# For every pNNNN.png without a pNNNN.json next to it, writes pNNNN.json:
#   {"w": <image width>, "h": <image height>,
#    "lines": [{"t": "text", "x": left, "y": top, "r": right, "b": bottom}, ...]}
# Line boxes are kept so the Python side can put two-column pages in
# reading order (Windows OCR returns lines roughly top to bottom across columns).
param([Parameter(Mandatory = $true)][string]$Folder, [string]$Lang = "tr")

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
[void][Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
[void][Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime]

# WinRT async -> blocking call
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
function Wait-Op($op, [Type]$type) {
    $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; $t.Result
}

$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($Lang))
if ($null -eq $engine) { throw "Windows OCR language '$Lang' is not installed" }

$todo = Get-ChildItem -LiteralPath $Folder -Filter "p*.png" | Where-Object {
    -not (Test-Path -LiteralPath ([IO.Path]::ChangeExtension($_.FullName, ".json"))) } | Sort-Object Name
foreach ($png in $todo) {
    $file = Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($png.FullName)) ([Windows.Storage.StorageFile])
    $stream = Wait-Op ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $decoder = Wait-Op ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bmp = Wait-Op ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $res = Wait-Op ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
    $lines = foreach ($ln in $res.Lines) {
        $xs = $ln.Words | ForEach-Object { $_.BoundingRect }
        [ordered]@{
            t = $ln.Text
            x = [int](($xs | Measure-Object X -Minimum).Minimum)
            y = [int](($xs | Measure-Object Y -Minimum).Minimum)
            r = [int](($xs | ForEach-Object { $_.X + $_.Width } | Measure-Object -Maximum).Maximum)
            b = [int](($xs | ForEach-Object { $_.Y + $_.Height } | Measure-Object -Maximum).Maximum)
        }
    }
    $out = [ordered]@{ w = $bmp.PixelWidth; h = $bmp.PixelHeight; lines = @($lines) }
    $json = $out | ConvertTo-Json -Depth 4 -Compress
    [IO.File]::WriteAllText([IO.Path]::ChangeExtension($png.FullName, ".json"), $json, [Text.UTF8Encoding]::new($false))
    $bmp.Dispose(); $stream.Dispose()
    Write-Output $png.Name
}
