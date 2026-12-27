@echo off
setlocal
set "EUROSAT_SERVER=gsn2@slurm-client1.cin.ufpe.br"
set "EUROSAT_REMOTE=/home/CIN/gsn2/eurosat-apuana"
set "EUROSAT_RESULTS=%~dp0results"
set "EUROSAT_ZIP=%EUROSAT_RESULTS%\eurosat-apuana-resultados.zip"
set "EUROSAT_PART=%EUROSAT_ZIP%.%RANDOM%-%RANDOM%.part"

if not exist "%EUROSAT_RESULTS%" mkdir "%EUROSAT_RESULTS%"
if not exist "%EUROSAT_RESULTS%" exit /b 1

ssh.exe -o ConnectTimeout=15 "%EUROSAT_SERVER%" "cd %EUROSAT_REMOTE% && python3 - --all" < "%~dp0cluster\collect_overnight_results.py" > "%EUROSAT_PART%"
if errorlevel 1 goto fail

tar.exe -tf "%EUROSAT_PART%" > nul
if errorlevel 1 goto fail

tar.exe -xf "%EUROSAT_PART%" -C "%EUROSAT_RESULTS%"
if errorlevel 1 goto fail
move /y "%EUROSAT_PART%" "%EUROSAT_ZIP%" >nul
if errorlevel 1 goto fail

echo Resultados em "%EUROSAT_RESULTS%\eurosat-apuana-resultados"
exit /b 0

:fail
if exist "%EUROSAT_PART%" del /q "%EUROSAT_PART%"
echo Falha ao coletar, baixar ou extrair os resultados. Confira a mensagem acima.
exit /b 1
