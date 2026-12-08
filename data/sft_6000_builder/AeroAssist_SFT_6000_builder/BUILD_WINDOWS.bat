@echo off
setlocal
cd /d "%~dp0"
set /p "V2=Chemin du dossier data\processed\v2 : "
if not exist "%V2%\train\nlg.jsonl" (
 echo Fichier train\nlg.jsonl introuvable.
 pause
 exit /b 1
)
py -3 -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install datasets
if errorlevel 1 goto fail
.venv\Scripts\python.exe build.py --v2 "%V2%"
if errorlevel 1 goto fail
echo Corpus construit. Voir output\audit.json et README.md.
pause
exit /b 0
:fail
echo Construction interrompue. Lire les erreurs ci-dessus. Aucun remplissage artificiel.
pause
exit /b 1
