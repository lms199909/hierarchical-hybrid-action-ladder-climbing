@echo off
chcp 65001 >nul
setlocal
rem ============================================================
rem  E4 rule-scheduling baseline (no learning at the high level)
rem  Only the high-level decision is replaced; the three stage
rem  policies keep using the trained checkpoints.
rem  Result: results\main_hhppo\test\seed0\logs\full_climb_rule_result.json
rem ============================================================
set "COMPLETE_RULE_DECISION=1"
set "ROOT=%~dp0"
set "WEBOTS=D:\Webots\Webots2021a\Webots\msys64\mingw64\bin\webots.exe"
set "WORLD=%ROOT%vendor\main_hhppo\worlds\jiu_jia_zhua3.wbt"

if not exist "%WEBOTS%" goto no_webots
if not exist "%WORLD%" goto no_world

if exist "%ROOT%rule_mode.flag" del /q "%ROOT%rule_mode.flag"
type nul > "%ROOT%rule_mode.flag"

echo [E4] COMPLETE_RULE_DECISION=%COMPLETE_RULE_DECISION%
echo [E4] FLAG  = %ROOT%rule_mode.flag
echo [E4] WORLD = %WORLD%
echo [E4] Starting Webots, this window will wait until it closes...
echo.

start /wait "" "%WEBOTS%" "%WORLD%"

if exist "%ROOT%rule_mode.flag" del /q "%ROOT%rule_mode.flag"
echo [E4] Webots closed, flag removed.
goto end

:no_webots
echo [ERROR] webots.exe not found: %WEBOTS%
goto end

:no_world
echo [ERROR] world file not found: %WORLD%
goto end

:end
echo.
pause
