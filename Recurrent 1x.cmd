@rem SPDX-License-Identifier: MIT
@echo off
setlocal DisableDelayedExpansion
set "player=%USERPROFILE%\scoop\apps\mpv\current\mpv.exe"
if not exist "%player%" set "player=mpv.exe"
set "view=--fullscreen"
if "%~1"=="" set "view=--idle=yes --force-window=yes --title=Drop-a-movie-here-then-press-F"
start "" "%player%" --no-config --load-scripts=no --no-resume-playback --no-save-position-on-quit --vo=gpu-next --gpu-api=vulkan --vulkan-swap-mode=immediate --hwdec=no --scale=lanczos --cscale=bicubic_fast --dscale=mitchell --gpu-shader-cache-dir="%~dp0Player\cache" --glsl-shader="%~dp0Player\recurrent.glsl" --script="%~dp0Player\cinema.lua" %view% -- %*
