param([string]$Root = (Split-Path -Parent $PSScriptRoot))
$ErrorActionPreference = 'Stop'
$sourceDir = Join-Path $Root '01_raw'
[void](New-Item -ItemType Directory -Force -Path $sourceDir)
$sources = [ordered]@{}
foreach ($year in 2023..2025) {
    $sources["chemistry_$year.csv"] = "https://cd.epic.epd.gov.hk/riverpsi/en/riverhistorical/river-historical-$year-en.csv"
    $sources["river_report_$year.pdf"] = "https://www.epd.gov.hk/epd/sites/default/files/epd/english/environmentinhk/water/hkwqrc/files/waterquality/annual-report/riverreport$year.pdf"
}
$sources['river_dictionary.pdf'] = 'https://cd.epic.epd.gov.hk/riverpsi/historical_river_data_dictionary_en.pdf'
foreach ($year in 2024..2025) {
    $sources["hko_daily_rain_$year.csv"] = "https://data.weather.gov.hk/weatherAPI/cis/csvfile/HKO/$year/daily_HKO_RF_$year.csv"
}
$manifest = Join-Path $sourceDir 'source_manifest.csv'
$frozen = @{}
if (Test-Path -LiteralPath $manifest) {
    Import-Csv -LiteralPath $manifest | ForEach-Object { $frozen[$_.file] = $_ }
}
$records = foreach ($name in $sources.Keys) {
    $file = Join-Path $sourceDir $name
    if (!(Test-Path -LiteralPath $file)) {
        $partial = "$file.download"
        Invoke-WebRequest -UseBasicParsing -Uri $sources[$name] -OutFile $partial
        if ($frozen.ContainsKey($name) -and ((Get-FileHash -LiteralPath $partial).Hash -ne $frozen[$name].sha256)) {
            throw "Upstream file differs from the study snapshot: $name. Inspect the .download file separately."
        }
        Move-Item -LiteralPath $partial -Destination $file
    }
    $item = Get-Item -LiteralPath $file
    $digest = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
    $downloadDate = $item.CreationTime.ToString('yyyy-MM-dd')
    if ($frozen.ContainsKey($name)) {
        if ($digest -ne $frozen[$name].sha256) { throw "Local checksum differs from frozen manifest: $name" }
        $downloadDate = $frozen[$name].retrieval_date
    }
    [pscustomobject]@{file=$name; url=$sources[$name]; retrieval_date=$downloadDate; bytes=$item.Length; sha256=$digest}
}
$records | Export-Csv -NoTypeInformation -Encoding UTF8 -LiteralPath $manifest
$records | Format-Table file,bytes,retrieval_date
