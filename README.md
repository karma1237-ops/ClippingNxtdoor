# ClippingNxtdoor — pipeline automatique de clips verticaux

Vidéo longue YouTube/Twitch → clips 9:16 sous-titrés → publication programmée.

| Étape | Outil | Équivalent dans la vidéo |
|---|---|---|
| 1. Téléchargement | yt-dlp | yt-dlp |
| 2. Transcription mot à mot | faster-whisper (CPU) | ClipsAI (WhisperX) |
| 3. Choix des moments forts | Claude (ou heuristique locale) | ClipsAI (TextTiling) |
| 4. Recadrage 9:16 + sous-titres | OpenCV YuNet + ffmpeg/libass | ClipsAI (pyannote + détection) |
| 5. Publication | API publique Postiz | Postiz |

## Installation (une fois)
```
setup.bat
```
Puis remplis `.env` (clé Claude conseillée, Postiz facultatif).

## Utilisation
```
run.bat "https://www.youtube.com/watch?v=XXXX" --clips 5 --lang fr
run.bat "https://www.twitch.tv/videos/123456789" --clips 8 --min 25 --max 50
run.bat ma_video.mp4 --model medium
run.bat --postiz-list                       # ids des comptes connectés dans Postiz
run.bat URL --post --post-start "2026-12-04 18:00" --post-every 3
```
Options utiles : `--limit 20` (seulement les 20 premières minutes), `--no-captions`, `--no-ai`.

Résultat : `output/<video>/clip_XX_*.mp4` + `clips.json` (titres, descriptions, hashtags, minutages)
+ fichiers `.ass` des sous-titres (modifiables).

## Recadrage
- Visage détecté de façon stable → la caméra suit le visage (zone morte + amorti, pas de tremblement).
- Sinon (slides, gameplay, plans larges) → vidéo entière au centre sur fond flouté.

## Postiz
Postiz s'auto-héberge avec Docker (https://docs.postiz.com) ou s'utilise en cloud.
Connecte tes comptes TikTok / YouTube / Instagram / X dans Postiz, crée une clé API
(Settings → Public API), puis renseigne `POSTIZ_URL`, `POSTIZ_API_KEY` et `POSTIZ_INTEGRATIONS`.
Certains réseaux demandent des réglages propres (ex. confidentialité TikTok) : mets-les dans
`POSTIZ_SETTINGS` sous forme JSON `{"<id du compte>": {...}}`.
