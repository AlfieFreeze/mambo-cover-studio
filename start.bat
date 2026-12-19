@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
set "PY=%CD%\08_tools\environments\studio\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing Python environment. See README.md.
  exit /b 1
)
if not "%~1"=="" goto cli
echo.
echo   本地翻唱工作室  /  曼波
echo.
echo   1   翻唱投放区歌曲  [卡通曼波 / FLAC + MP3]
echo   2   只将新歌曲复制入库
echo   3   只为已入库歌曲分轨
echo   4   查看曲库
echo   5   检查显卡、依赖和声音模型
echo   6   合成测试音并验证全流程
echo   0   退出
echo.
choice /c 1234560 /n /m "请选择 [1-6, 0] "
if errorlevel 7 exit /b 0
if errorlevel 6 (set TASK=test) else if errorlevel 5 (set TASK=check) else if errorlevel 4 (set TASK=list) else if errorlevel 3 (set TASK=separate) else if errorlevel 2 (set TASK=import) else (set TASK=batch)
"%PY%" -u src\studio.py %TASK%
set "RESULT=%ERRORLEVEL%"
pause
exit /b %RESULT%
:cli
"%PY%" -u src\studio.py %*
exit /b %ERRORLEVEL%
