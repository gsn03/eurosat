@echo off
setlocal
rem Envia ao Apuana a avaliacao no conjunto de teste. Pode ser repetido: o que ja foi testado e pulado.
set "EUROSAT_BUNDLE=%TEMP%\eurosat-teste-%RANDOM%-%RANDOM%.tar"
tar.exe -cf "%EUROSAT_BUNDLE%" -C "%~dp0." --exclude=__pycache__ eurosat cluster/submit-test.sh cluster/teste.csv
set "EUROSAT_EXIT=%errorlevel%"
if not "%EUROSAT_EXIT%"=="0" goto cleanup
ssh.exe -o ConnectTimeout=15 gsn2@slurm-client1.cin.ufpe.br "umask 077; cd ~/eurosat-apuana && mkdir -p .code && source_dir=$(mktemp -d .code/teste-XXXXXX) && tar -xf - -C $source_dir && bash $source_dir/cluster/submit-test.sh" < "%EUROSAT_BUNDLE%"
set "EUROSAT_EXIT=%errorlevel%"

:cleanup
if exist "%EUROSAT_BUNDLE%" del /q "%EUROSAT_BUNDLE%"
if not "%EUROSAT_EXIT%"=="0" echo O envio falhou. Confira a mensagem acima.
pause
exit /b %EUROSAT_EXIT%
