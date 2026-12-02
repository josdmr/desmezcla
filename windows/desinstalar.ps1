# Desinstalador de Desmezcla para Windows 10/11.
# Se abre desde «Aplicaciones instaladas» de Windows, desde el menú Inicio («Desinstalar Desmezcla») o desde la app
# (Versión > Desinstalar). Quita lo que instaló instalar.ps1:
#   - %LOCALAPPDATA%\Desmezcla (programa, su Python propio, librerías, registros)
#   - el Python 3.12 que instaló SOLO para Desmezcla (únicamente si está registrado dentro de esa carpeta)
#   - los accesos directos «Desmezcla» del escritorio y del menú Inicio, y la entrada de «Aplicaciones instaladas»
# Tus canciones (Música\Desmezcla) se conservan salvo que marques la casilla.
# No toca ffmpeg (lo instala winget para todo el sistema), Vital ni sus presets, ni ningún otro Python.
param([switch]$Silencioso, [switch]$BorrarCanciones, [switch]$DesdeTemp)
$ErrorActionPreference = "Continue"

$Base   = Join-Path $env:LOCALAPPDATA "Desmezcla"
$PyDir  = Join-Path $Base "python"
$Musica = Join-Path ([Environment]::GetFolderPath("MyMusic")) "Desmezcla"
$Clave  = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Desmezcla"
$LogTmp = Join-Path $env:TEMP "desmezcla_desinstalacion.log"

# Este script vive dentro de la carpeta que hay que borrar: se copia a TEMP y se vuelve a lanzar desde allí.
if (-not $DesdeTemp -and $PSScriptRoot -and ($PSScriptRoot.TrimEnd('\') -ieq $Base.TrimEnd('\'))) {
    $copia = Join-Path $env:TEMP "desmezcla_desinstalar.ps1"
    Copy-Item $PSCommandPath $copia -Force
    $args2 = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$copia`"", "-DesdeTemp")
    if ($Silencioso) { $args2 += "-Silencioso" }
    if ($BorrarCanciones) { $args2 += "-BorrarCanciones" }
    Start-Process -FilePath "powershell.exe" -ArgumentList $args2 -WindowStyle Hidden
    exit 0
}

function Anotar($t) { "$(Get-Date -Format s)  $t" | Out-File -FilePath $LogTmp -Append -Encoding utf8 }
"=== Desinstalación $(Get-Date) ===" | Out-File -FilePath $LogTmp -Encoding utf8

# ------------------------------------------------------------------ confirmación
if (-not $Silencioso) {
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    [System.Windows.Forms.Application]::EnableVisualStyles()
    $fondo = [System.Drawing.Color]::FromArgb(32, 38, 42)
    $texto = [System.Drawing.Color]::FromArgb(219, 227, 231)
    $suave = [System.Drawing.Color]::FromArgb(149, 162, 170)

    $f = New-Object System.Windows.Forms.Form
    $f.Text = "Desinstalar Desmezcla"
    $f.Size = New-Object System.Drawing.Size(520, 300)
    $f.StartPosition = "CenterScreen"; $f.FormBorderStyle = "FixedDialog"; $f.MaximizeBox = $false; $f.MinimizeBox = $false
    $f.BackColor = $fondo; $f.ForeColor = $texto
    $ico = Join-Path $Base "desmezcla.ico"
    if (Test-Path $ico) { $f.Icon = New-Object System.Drawing.Icon($ico) }

    $t = New-Object System.Windows.Forms.Label
    $t.Text = "¿Desinstalar Desmezcla?"; $t.Font = New-Object System.Drawing.Font("Segoe UI Semibold", 15)
    $t.AutoSize = $true; $t.Location = New-Object System.Drawing.Point(24, 20); $f.Controls.Add($t)

    $d = New-Object System.Windows.Forms.Label
    $d.Text = "Se quitan el programa, su Python propio, las librerías y los accesos directos " +
              "(carpeta $Base).`n`nTus canciones convertidas están en:`n$Musica"
    $d.Font = New-Object System.Drawing.Font("Segoe UI", 9); $d.ForeColor = $suave
    $d.Size = New-Object System.Drawing.Size(470, 90); $d.Location = New-Object System.Drawing.Point(26, 60); $f.Controls.Add($d)

    $cb = New-Object System.Windows.Forms.CheckBox
    $cb.Text = "Borrar también mis canciones (no se puede deshacer)"
    $cb.Font = New-Object System.Drawing.Font("Segoe UI", 9); $cb.AutoSize = $true
    $cb.Location = New-Object System.Drawing.Point(26, 158); $f.Controls.Add($cb)

    $si = New-Object System.Windows.Forms.Button
    $si.Text = "Desinstalar"; $si.Size = New-Object System.Drawing.Size(120, 32); $si.Location = New-Object System.Drawing.Point(244, 206)
    $si.BackColor = [System.Drawing.Color]::FromArgb(242, 154, 46); $si.ForeColor = [System.Drawing.Color]::FromArgb(29, 19, 5)
    $si.FlatStyle = "Flat"; $si.DialogResult = [System.Windows.Forms.DialogResult]::OK; $f.Controls.Add($si)

    $no = New-Object System.Windows.Forms.Button
    $no.Text = "Cancelar"; $no.Size = New-Object System.Drawing.Size(110, 32); $no.Location = New-Object System.Drawing.Point(374, 206)
    $no.FlatStyle = "Flat"; $no.DialogResult = [System.Windows.Forms.DialogResult]::Cancel; $f.Controls.Add($no)
    $f.AcceptButton = $no; $f.CancelButton = $no      # Intro no desinstala por accidente

    if ($f.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { Anotar "Cancelada"; exit 0 }
    $BorrarCanciones = $cb.Checked
    if ($BorrarCanciones -and (Test-Path $Musica)) {
        $r = [System.Windows.Forms.MessageBox]::Show("Se borrarán TODAS tus canciones convertidas de:`n$Musica`n`n¿Seguro?",
            "Desinstalar Desmezcla", "YesNo", "Warning", "Button2")
        if ($r -ne "Yes") { $BorrarCanciones = $false }
    }
}

# ------------------------------------------------------------------ 1. cerrar Desmezcla si está abierta
Anotar "Cerrando Desmezcla"
try { Invoke-WebRequest -Uri "http://127.0.0.1:5173/api/salir" -Method POST -UseBasicParsing -TimeoutSec 3 | Out-Null } catch { }
Start-Sleep -Seconds 2
Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($Base, [StringComparison]::OrdinalIgnoreCase) } |
    ForEach-Object { Anotar "Cerrando proceso $($_.Name) ($($_.Id))"; Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 1

# ------------------------------------------------------------------ 2. el Python que se instaló solo para Desmezcla
# Solo si Windows lo tiene registrado DENTRO de la carpeta de Desmezcla (si no, es otro Python y no se toca).
try {
    foreach ($v in @("3.12", "3.11", "3.13", "3.10")) {
        $ip = (Get-ItemProperty "HKCU:\Software\Python\PythonCore\$v\InstallPath" -ErrorAction SilentlyContinue)."(default)"
        if (-not $ip -or -not $ip.TrimEnd('\').Equals($PyDir.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase)) { continue }
        $entradas = Get-ChildItem "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall" -ErrorAction SilentlyContinue |
            ForEach-Object { Get-ItemProperty $_.PSPath } |
            Where-Object { $_.DisplayName -like "Python $v*" -and $_.QuietUninstallString -and $_.BundleCachePath }
        foreach ($e in $entradas) {
            Anotar "Desinstalando $($e.DisplayName): $($e.QuietUninstallString)"
            Start-Process -FilePath "cmd.exe" -ArgumentList "/c", $e.QuietUninstallString -Wait -WindowStyle Hidden
        }
    }
} catch { Anotar "Python: $_" }

# ------------------------------------------------------------------ 3. accesos directos (solo los que apuntan a Desmezcla)
$ws = New-Object -ComObject WScript.Shell
$menu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
foreach ($lnk in @((Join-Path ([Environment]::GetFolderPath("Desktop")) "Desmezcla.lnk"), (Join-Path $menu "Desmezcla.lnk"),
                   (Join-Path $menu "Desinstalar Desmezcla.lnk"))) {
    if (-not (Test-Path $lnk)) { continue }
    try {
        $s = $ws.CreateShortcut($lnk)
        if ($s.TargetPath -like "$Base*" -or $s.Arguments -like "*$Base*") { Remove-Item $lnk -Force; Anotar "Quitado $lnk" }
    } catch { Anotar "Acceso directo ${lnk}: $_" }
}

# ------------------------------------------------------------------ 4. entrada de «Aplicaciones instaladas»
Remove-Item $Clave -Recurse -Force -ErrorAction SilentlyContinue

# ------------------------------------------------------------------ 5. la carpeta del programa
# Canciones guardadas dentro del programa (solo pasa si Windows no tenía carpeta Música): se rescatan al Escritorio.
$dentro = Join-Path $Base "app\proyectos"
if (-not $BorrarCanciones -and (Test-Path $dentro) -and (Get-ChildItem $dentro -Force -ErrorAction SilentlyContinue)) {
    $rescate = Join-Path ([Environment]::GetFolderPath("Desktop")) "Desmezcla - canciones"
    try { Move-Item $dentro $rescate -Force -ErrorAction Stop; Anotar "Canciones movidas a $rescate"; $Musica = $rescate } catch { Anotar "Rescate: $_" }
}
for ($k = 0; $k -lt 5 -and (Test-Path $Base); $k++) {
    Remove-Item $Base -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path $Base) { Start-Sleep -Seconds 2 }
}
$quedo = Test-Path $Base
if ($quedo) { Anotar "No se pudo borrar todo $Base (¿algún archivo abierto?)" }

# ------------------------------------------------------------------ 6. canciones (solo si se pidió)
if ($BorrarCanciones) {
    Remove-Item $Musica -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item (Join-Path ([Environment]::GetFolderPath("MyMusic")) "relevancia_autocorreccion.json") -Force -ErrorAction SilentlyContinue
    Anotar "Canciones borradas"
}

Anotar "Terminado"
if (-not $Silencioso) {
    $msg = if ($quedo) { "Desmezcla se desinstaló, pero quedaron archivos en uso en:`n$Base`n`nReinicia Windows y borra esa carpeta a mano." }
           elseif ($BorrarCanciones) { "Desmezcla se desinstaló por completo, también tus canciones." }
           else { "Desmezcla se desinstaló. Tus canciones siguen en:`n$Musica" }
    [System.Windows.Forms.MessageBox]::Show($msg, "Desinstalar Desmezcla", "OK", "Information") | Out-Null
}
exit 0
