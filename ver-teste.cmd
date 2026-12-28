@echo off
setlocal
rem Baixa os resultados do Apuana e compara teste com validacao.
call "%~dp0baixar-resultados-eurosat.cmd"
if errorlevel 1 (
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -X utf8 "%~dp0cluster\comparar_teste.py"
pause
