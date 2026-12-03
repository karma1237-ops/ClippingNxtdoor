@echo off
rem Installation : cree l'environnement Python et installe les dependances
cd /d "%~dps0"
python -m venv .venv || exit /b 1
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\pip.exe" install -r requirements.txt
if not exist .env copy .env.example .env
echo.
echo Installation terminee. Exemple :  run.bat "https://www.youtube.com/watch?v=..." --clips 5
