@echo off
title Ragnavoxel Over-The-Board GM Chess Studio (Vulkan 1.4)
cd /d c:\code\embodied-connectome
echo ====================================================================
echo   Ragnavoxel Over-The-Board Grandmaster Chess Studio (Vulkan 1.4)
echo   8-Hop 151.7M-Param Embodied Connectome (195,072 Kenyon Cells)
echo ====================================================================
echo.
.\.venv\Scripts\python.exe otb_gm_chess\otb_server.py %*
pause
