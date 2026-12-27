@echo off
setlocal

set "EUROSAT_ROUND=variantes"
if "%~1"=="" goto submit
if /i "%~1"=="variantes" goto submit
if /i "%~1"=="convnext" (
    set "EUROSAT_ROUND=convnext"
    goto submit
)
if /i "%~1"=="sementes" (
    set "EUROSAT_ROUND=sementes"
    goto submit
)
if /i "%~1"=="regularizacao" (
    set "EUROSAT_ROUND=regularizacao"
    goto submit
)
if /i "%~1"=="supervisao" (
    set "EUROSAT_ROUND=supervisao"
    goto submit
)
if /i "%~1"=="experimentos" (
    set "EUROSAT_ROUND=experimentos"
    goto versionado
)
if /i "%~1"=="robustez" (
    set "EUROSAT_ROUND=robustez"
    goto versionado
)
if /i "%~1"=="patches" (
    set "EUROSAT_ROUND=patches"
    goto versionado
)
if /i "%~1"=="noturno" (
    set "EUROSAT_ROUND=noturno"
    goto versionado
)
if /i "%~1"=="cronograma" (
    set "EUROSAT_ROUND=cronograma"
    goto versionado
)
echo Use %~nx0 [variantes, convnext, sementes, regularizacao, supervisao, experimentos, robustez, patches, noturno ou cronograma]
exit /b 2

:submit
ssh.exe -o ConnectTimeout=15 gsn2@slurm-client1.cin.ufpe.br "bash -s -- %EUROSAT_ROUND%" < "%~dp0cluster\submit-architecture-round.sh"
exit /b %errorlevel%

:versionado
set "EUROSAT_BUNDLE=%TEMP%\eurosat-%EUROSAT_ROUND%-%RANDOM%-%RANDOM%.tar"
set "EUROSAT_MATRICES=cluster/%EUROSAT_ROUND%.csv"
if /i "%EUROSAT_ROUND%"=="noturno" set "EUROSAT_MATRICES=cluster/patches.csv cluster/adicionais.csv"
tar.exe -cf "%EUROSAT_BUNDLE%" -C "%~dp0." --exclude=__pycache__ eurosat cluster/submit-architecture-round.sh cluster/train-array.sh %EUROSAT_MATRICES%
set "EUROSAT_EXIT=%errorlevel%"
if not "%EUROSAT_EXIT%"=="0" goto cleanup
ssh.exe -o ConnectTimeout=15 gsn2@slurm-client1.cin.ufpe.br "umask 077; cd ~/eurosat-apuana && mkdir -p .code && source_dir=$(mktemp -d .code/%EUROSAT_ROUND%-XXXXXX) && tar -xf - -C $source_dir && bash $source_dir/cluster/submit-architecture-round.sh %EUROSAT_ROUND%" < "%EUROSAT_BUNDLE%"
set "EUROSAT_EXIT=%errorlevel%"

:cleanup
if exist "%EUROSAT_BUNDLE%" del /q "%EUROSAT_BUNDLE%"
exit /b %EUROSAT_EXIT%
