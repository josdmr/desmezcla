# Instalador de Desmezcla para Windows 10/11 (lo abre Desmezcla.exe).
# Instala todo dentro de %LOCALAPPDATA%\Desmezcla sin tocar el resto del sistema:
# su propio Python 3.12, las librerías, el modelo de separación y los accesos directos.
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$Origen  = Split-Path -Parent $PSScriptRoot          # carpeta descomprimida
$Base    = Join-Path $env:LOCALAPPDATA "Desmezcla"
$AppDir  = Join-Path $Base "app"
$PyDir   = Join-Path $Base "python"
$Venv    = Join-Path $Base "venv"
$Log     = Join-Path $Base "instalacion.log"
$PyVer   = "3.12.10"
$PyUrl   = "https://www.python.org/ftp/python/$PyVer/python-$PyVer-amd64.exe"
New-Item -ItemType Directory -Force -Path $Base | Out-Null
"=== Instalación $(Get-Date) ===" | Out-File -FilePath $Log -Encoding utf8

# ------------------------------------------------------------------ ventana
$fondo = [System.Drawing.Color]::FromArgb(22, 26, 38)
$panel = [System.Drawing.Color]::FromArgb(30, 35, 50)
$texto = [System.Drawing.Color]::FromArgb(232, 234, 241)
$suave = [System.Drawing.Color]::FromArgb(142, 149, 169)
$naranja = [System.Drawing.Color]::FromArgb(242, 165, 65)

$f = New-Object System.Windows.Forms.Form
$f.Text = "Instalando Desmezcla"
$f.Size = New-Object System.Drawing.Size(560, 330)
$f.StartPosition = "CenterScreen"
$f.FormBorderStyle = "FixedDialog"
$f.MaximizeBox = $false
$f.BackColor = $fondo
$f.ForeColor = $texto
$ico = Join-Path $PSScriptRoot "desmezcla.ico"
if (Test-Path $ico) { $f.Icon = New-Object System.Drawing.Icon($ico) }

$logo = New-Object System.Windows.Forms.PictureBox
$png = Join-Path $PSScriptRoot "desmezcla.png"
if (Test-Path $png) { $logo.Image = [System.Drawing.Image]::FromFile($png) }
$logo.SizeMode = "Zoom"; $logo.Location = New-Object System.Drawing.Point(28, 26); $logo.Size = New-Object System.Drawing.Size(56, 56)
$f.Controls.Add($logo)

$titulo = New-Object System.Windows.Forms.Label
$titulo.Text = "Desmezcla"; $titulo.Font = New-Object System.Drawing.Font("Segoe UI Semibold", 20)
$titulo.AutoSize = $true; $titulo.Location = New-Object System.Drawing.Point(96, 24)
$f.Controls.Add($titulo)

$sub = New-Object System.Windows.Forms.Label
$sub.Text = "Música a MIDI por instrumento · se instala en tu PC, nada se sube a internet"
$sub.Font = New-Object System.Drawing.Font("Segoe UI", 9); $sub.ForeColor = $suave
$sub.AutoSize = $true; $sub.Location = New-Object System.Drawing.Point(99, 62)
$f.Controls.Add($sub)

$paso = New-Object System.Windows.Forms.Label
$paso.Text = "Preparando…"; $paso.Font = New-Object System.Drawing.Font("Segoe UI Semibold", 11)
$paso.AutoSize = $false; $paso.Size = New-Object System.Drawing.Size(500, 26); $paso.Location = New-Object System.Drawing.Point(28, 118)
$f.Controls.Add($paso)

$barra = New-Object System.Windows.Forms.ProgressBar
$barra.Location = New-Object System.Drawing.Point(28, 150); $barra.Size = New-Object System.Drawing.Size(490, 14)
$barra.Minimum = 0; $barra.Maximum = 100; $barra.Style = "Continuous"
$f.Controls.Add($barra)

$detalle = New-Object System.Windows.Forms.Label
$detalle.Text = ""; $detalle.Font = New-Object System.Drawing.Font("Consolas", 8.5); $detalle.ForeColor = $suave
$detalle.AutoSize = $false; $detalle.Size = New-Object System.Drawing.Size(490, 36); $detalle.Location = New-Object System.Drawing.Point(28, 174)
$f.Controls.Add($detalle)

$nota = New-Object System.Windows.Forms.Label
$nota.Text = "La primera vez tarda entre 10 y 20 minutos (descarga unos 3 GB). No cierres esta ventana."
$nota.Font = New-Object System.Drawing.Font("Segoe UI", 9); $nota.ForeColor = $suave
$nota.AutoSize = $false; $nota.Size = New-Object System.Drawing.Size(490, 36); $nota.Location = New-Object System.Drawing.Point(28, 222)
$f.Controls.Add($nota)

$f.Show(); [System.Windows.Forms.Application]::DoEvents()

function Mostrar($t, $p) {
    $paso.Text = $t; if ($p -ge 0) { $barra.Value = [Math]::Min(100, $p) }
    "--- $t" | Out-File -FilePath $Log -Append -Encoding utf8
    [System.Windows.Forms.Application]::DoEvents()
}

# Ejecuta un programa sin congelar la ventana y muestra su última línea de salida
function Ejecutar($exe, $argumentos, $desde, $hasta) {
    if (-not (Test-Path $exe)) { throw "No existe el programa que hay que ejecutar: $exe" }
    $out = Join-Path $Base "paso.out"; $err = Join-Path $Base "paso.err"
    Remove-Item $out, $err -ErrorAction SilentlyContinue
    $p = Start-Process -FilePath $exe -ArgumentList $argumentos -NoNewWindow -PassThru `
         -RedirectStandardOutput $out -RedirectStandardError $err
    $null = $p.Handle   # sin esto, PowerShell 5.1 puede perder el código de salida
    $t0 = Get-Date
    while (-not $p.HasExited) {
        Start-Sleep -Milliseconds 200
        $ultima = ""
        foreach ($a in @($out, $err)) {
            if (Test-Path $a) {
                $l = Get-Content $a -Tail 1 -ErrorAction SilentlyContinue
                if ($l) { $ultima = "$l" }
            }
        }
        if ($ultima.Length -gt 90) { $ultima = $ultima.Substring(0, 90) + "…" }
        $detalle.Text = $ultima
        # avance aproximado dentro del paso (no sabemos cuánto falta: se acerca poco a poco)
        $seg = ((Get-Date) - $t0).TotalSeconds
        $barra.Value = [Math]::Min($hasta, [int]($desde + ($hasta - $desde) * (1 - [Math]::Exp(-$seg / 120))))
        [System.Windows.Forms.Application]::DoEvents()
    }
    $p.WaitForExit()
    foreach ($a in @($out, $err)) { if (Test-Path $a) { Get-Content $a | Out-File -FilePath $Log -Append -Encoding utf8 } }
    if ($p.ExitCode -ne 0) { throw "Falló: $exe $argumentos (código $($p.ExitCode))" }
    $barra.Value = $hasta
}

try {
    # 1. Copiar la app
    Mostrar "Copiando Desmezcla…" 2
    if (Test-Path $AppDir) {
        Get-ChildItem $AppDir -Exclude "proyectos" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    }
    New-Item -ItemType Directory -Force -Path $AppDir | Out-Null
    Get-ChildItem $Origen -Force | Where-Object { $_.Name -notin @(".venv", "__pycache__", "windows", "Desmezcla.exe") } |
        ForEach-Object { Copy-Item $_.FullName -Destination $AppDir -Recurse -Force }
    Get-ChildItem $PSScriptRoot -File | Where-Object { $_.Extension -in @(".ps1", ".ico", ".png") } |
        ForEach-Object { Copy-Item $_.FullName -Destination $Base -Force }
    Copy-Item (Join-Path $Origen "Desmezcla.exe") -Destination (Join-Path $Base "Desmezcla.exe") -Force

    # 2. Python propio (con comprobación real de que python.exe existe después de cada intento)
    $py = Join-Path $PyDir "python.exe"
    if (-not (Test-Path $py)) {
        Mostrar "Descargando Python $PyVer…" 5
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $inst = Join-Path $env:TEMP "python-$PyVer-amd64.exe"
        try {
            (New-Object System.Net.WebClient).DownloadFile($PyUrl, $inst)
            Mostrar "Instalando Python (solo para Desmezcla)…" 9
            Ejecutar $inst "/quiet InstallAllUsers=0 TargetDir=`"$PyDir`" Include_launcher=0 Include_test=0 Include_doc=0 PrependPath=0 Shortcuts=0 AssociateFiles=0" 9 12
        } catch { "Instalador de Python: $($_.Exception.Message)" | Out-File -FilePath $Log -Append -Encoding utf8 }
    }
    if (-not (Test-Path $py)) {
        # El instalador oficial no instala nada si Windows cree que esa versión ya está (aunque se haya borrado
        # su carpeta) y aun así termina "bien". Plan B: el paquete oficial de Python en zip (NuGet), sin registro.
        "python.exe no apareció en $PyDir tras el instalador: se usa el paquete zip" | Out-File -FilePath $Log -Append -Encoding utf8
        Mostrar "Descargando Python $PyVer (paquete zip)…" 12
        try {
            $zip = Join-Path $env:TEMP "python-$PyVer.zip"
            (New-Object System.Net.WebClient).DownloadFile("https://www.nuget.org/api/v2/package/python/$PyVer", $zip)
            $tmpz = Join-Path $env:TEMP "python-$PyVer-zip"
            Remove-Item $tmpz -Recurse -Force -ErrorAction SilentlyContinue
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $tmpz)
            New-Item -ItemType Directory -Force -Path $PyDir | Out-Null
            Copy-Item (Join-Path $tmpz "tools\*") -Destination $PyDir -Recurse -Force
        } catch { "Paquete zip de Python: $($_.Exception.Message)" | Out-File -FilePath $Log -Append -Encoding utf8 }
    }
    if (-not (Test-Path $py)) {
        # Plan C: un Python 3.10-3.13 que ya tengas instalado (solo se usa para crear el entorno de Desmezcla)
        $cands = @()
        foreach ($raiz in @("HKCU:\Software\Python\PythonCore", "HKLM:\Software\Python\PythonCore")) {
            foreach ($v in @("3.12", "3.11", "3.13", "3.10")) {
                $k = Join-Path $raiz "$v\InstallPath"
                $ruta = (Get-ItemProperty -Path $k -ErrorAction SilentlyContinue)."(default)"
                if ($ruta) { $cands += (Join-Path $ruta "python.exe") }
            }
        }
        foreach ($v in @("312", "311", "313", "310")) { $cands += (Join-Path $env:LOCALAPPDATA "Programs\Python\Python$v\python.exe") }
        $lanzador = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($lanzador) {
            foreach ($v in @("3.12", "3.11", "3.13", "3.10")) {
                try {
                    $r = & $lanzador.Source "-$v" -c "import sys; print(sys.executable)" 2>$null
                    if ($LASTEXITCODE -eq 0 -and $r) { $cands += "$r".Trim() }
                } catch { }
            }
        }
        $py = $cands | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
        "Python encontrado en el sistema: $py" | Out-File -FilePath $Log -Append -Encoding utf8
    }
    if (-not $py -or -not (Test-Path $py)) {
        throw "No se pudo instalar ni encontrar Python. Instala Python 3.12 desde python.org (marca 'Add python.exe to PATH') y vuelve a abrir Desmezcla.exe."
    }
    "Python usado: $py" | Out-File -FilePath $Log -Append -Encoding utf8

    # 3. Entorno y librerías
    if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) {
        Mostrar "Creando el entorno…" 15
        Remove-Item $Venv -Recurse -Force -ErrorAction SilentlyContinue      # restos de un intento anterior
        Ejecutar $py "-m venv `"$Venv`"" 15 17
        if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) {
            throw "Se creó el entorno pero falta $Venv\Scripts\python.exe (¿antivirus bloqueando?). Revisa instalacion.log."
        }
    }
    $vpy = Join-Path $Venv "Scripts\python.exe"
    Mostrar "Actualizando pip…" 18
    Ejecutar $vpy "-m pip install --upgrade pip" 18 20

    # GPU NVIDIA: se elige la versión de CUDA que admite el driver instalado (si no hay, se usa la CPU)
    $smi = Get-Command "nvidia-smi.exe" -ErrorAction SilentlyContinue
    if (-not $smi) {
        foreach ($c in @("$env:SystemRoot\System32\nvidia-smi.exe", "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe")) {
            if (Test-Path $c) { $smi = Get-Item $c; break }
        }
    }
    $indice = $null
    if ($smi) {
        try {
            $txt = & $smi.Source 2>$null | Out-String
            if ($txt -match "CUDA Version:\s*([\d.]+)") {
                $cv = [double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture)
                # RTX serie 50 (Blackwell, capacidad 12.x): solo CUDA 12.8 o posterior
                $cc = 0
                try { $cc = [double]::Parse(((& $smi.Source --query-gpu=compute_cap --format=csv,noheader 2>$null) | Select-Object -First 1).Trim(), [Globalization.CultureInfo]::InvariantCulture) } catch { $cc = 0 }
                if ($cc -eq 0 -and $txt -match "RTX\s*50\d0") { $cc = 12.0 }
                if ($cv -ge 12.8) { $indice = "cu128" } elseif ($cc -ge 12) { $indice = $null } elseif ($cv -ge 12.6) { $indice = "cu126" } elseif ($cv -ge 12.4) { $indice = "cu124" } elseif ($cv -ge 11.8) { $indice = "cu118" }
            }
        } catch { $indice = $null }
    }
    if ($indice) {
        Mostrar "Instalando PyTorch con aceleración NVIDIA ($indice, la descarga más grande)…" 20
        Ejecutar $vpy "-m pip install torch torchaudio --index-url https://download.pytorch.org/whl/$indice --extra-index-url https://pypi.org/simple" 20 55
    } else {
        Mostrar "Instalando PyTorch (la descarga más grande)…" 20
        Ejecutar $vpy "-m pip install torch torchaudio" 20 55
    }
    Mostrar "Instalando las librerías de audio y música…" 55
    Ejecutar $vpy "-m pip install -r `"$(Join-Path $AppDir 'requirements.txt')`"" 55 78
    Ejecutar $vpy "-m pip install --no-deps basic-pitch" 78 80
    # Comprobación real: cada librería se importa; las que quedaron a medias se reinstalan (antivirus, cortes…)
    Mostrar "Comprobando las librerías…" 80
    try {
        Ejecutar $vpy "`"$(Join-Path $AppDir 'sistema.py')`" --reparar-librerias" 80 82
    } catch {
        throw "Alguna librería no se pudo instalar bien (revisa instalacion.log). Si tienes un antivirus, permite la carpeta $Base y vuelve a abrir Desmezcla.exe."
    }

    # 4. ffmpeg (para leer m4a/aac); opcional
    if (-not (Get-Command "ffmpeg.exe" -ErrorAction SilentlyContinue)) {
        if (Get-Command "winget.exe" -ErrorAction SilentlyContinue) {
            Mostrar "Instalando ffmpeg (para archivos m4a)…" 80
            try { Ejecutar "winget.exe" "install --id Gyan.FFmpeg -e --silent --accept-package-agreements --accept-source-agreements" 80 85 }
            catch { "ffmpeg no se pudo instalar (opcional): $_" | Out-File -FilePath $Log -Append -Encoding utf8 }
        }
    }

    # 5. Modelo de separación
    Mostrar "Descargando el modelo de separación de instrumentos…" 86
    Ejecutar $vpy "-c `"from demucs.pretrained import get_model; get_model('htdemucs_6s')`"" 86 96

    # 6. Accesos directos
    Mostrar "Creando accesos directos…" 97
    $ws = New-Object -ComObject WScript.Shell
    $exe = Join-Path $Base "Desmezcla.exe"
    foreach ($dir in @([Environment]::GetFolderPath("Desktop"), (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"))) {
        $lnk = $ws.CreateShortcut((Join-Path $dir "Desmezcla.lnk"))
        $lnk.TargetPath = $exe
        $lnk.WorkingDirectory = $Base
        $lnk.IconLocation = "$exe,0"
        $lnk.Description = "Convierte música a MIDI por instrumento"
        $lnk.Save()
    }
    Copy-Item (Join-Path $Origen "VERSION.txt") -Destination (Join-Path $AppDir "VERSION.txt") -Force -ErrorAction SilentlyContinue

    # 7. Desinstalador: acceso en el menú Inicio y entrada en «Aplicaciones instaladas» (solo para este usuario)
    $des = Join-Path $Base "desinstalar.ps1"
    if (Test-Path $des) {
        $orden = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$des`""
        $lnk = $ws.CreateShortcut((Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Desinstalar Desmezcla.lnk"))
        $lnk.TargetPath = "powershell.exe"
        $lnk.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$des`""
        $lnk.WorkingDirectory = $env:TEMP
        $lnk.IconLocation = "$exe,0"
        $lnk.Description = "Quita Desmezcla de este equipo"
        $lnk.Save()
        $clave = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Desmezcla"
        New-Item -Path $clave -Force | Out-Null
        $ver = (Get-Content (Join-Path $Origen "VERSION.txt") -ErrorAction SilentlyContinue | Select-Object -First 1)
        $valores = @{ DisplayName = "Desmezcla"; DisplayVersion = "$ver".Trim(); Publisher = "Desmezcla";
                      DisplayIcon = "$exe,0"; InstallLocation = $Base; UninstallString = $orden }
        foreach ($k in $valores.Keys) { New-ItemProperty -Path $clave -Name $k -Value $valores[$k] -PropertyType String -Force | Out-Null }
        New-ItemProperty -Path $clave -Name "NoModify" -Value 1 -PropertyType DWord -Force | Out-Null
        New-ItemProperty -Path $clave -Name "NoRepair" -Value 1 -PropertyType DWord -Force | Out-Null
    }

    Mostrar "¡Listo! Abriendo Desmezcla…" 100
    $detalle.Text = "Desde ahora ábrela con el icono Desmezcla del escritorio o del menú Inicio."
    Start-Sleep -Seconds 2
    Start-Process -FilePath $exe
    $f.Close()
}
catch {
    "ERROR: $_" | Out-File -FilePath $Log -Append -Encoding utf8
    $f.Hide()
    $msg = "La instalación no terminó.`n`n$_`n`nEl registro completo está en:`n$Log`n`nRevisa tu conexión a internet y vuelve a abrir Desmezcla.exe; continuará donde se quedó."
    [System.Windows.Forms.MessageBox]::Show($msg, "Desmezcla", "OK", "Error") | Out-Null
    exit 1
}
