@echo off
rem Lance Clipper avec le Python de l'environnement local (chemin court pour eviter les erreurs de DLL Windows)
"%~dps0.venv\Scripts\python.exe" "%~dps0clipper.py" %*
