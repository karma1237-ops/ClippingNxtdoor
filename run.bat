@echo off
rem Lance NxtdoorClipping avec le Python de l'environnement local (chemin court pour eviter les erreurs de DLL Windows)
"%~dps0.venv\Scripts\python.exe" "%~dps0nxtdoorclipping.py" %*
