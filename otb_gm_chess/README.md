# Ragnavoxel · Over-The-Board Grandmaster Chess Studio

Play Over-The-Board chess against the **8-Hop, 151.7M-Parameter Embodied Connectome** (`195,072` Kenyon Cells across pattern hops `2, 4, 6`), accelerated natively on your RTX 5070 via **Vulkan 1.4 (`VK_KHR_cooperative_matrix`)** and paired with **Ragnavoxel's Humanity Model**.

## Quick Launch (Windows)

Double-click **[Play_GM_Chess.bat](Play_GM_Chess.bat)** — it starts the local Vulkan 1.4 Connectome server and opens the Over-The-Board studio in your browser automatically.

Or from PowerShell:
```powershell
cd c:\code\embodied-connectome
.\.venv\Scripts\python.exe otb_gm_chess\otb_server.py
```

### Optional CLI Flags
- `--model runs\chess_gm_8h_16x_r7\chess_mind.vkchess` — choose a specific `.vkchess` checkpoint (defaults to newest `r7 -> r6 -> r5 -> r4`).
- `--port 8765` — custom HTTP port.
- `--no-browser` — start the server without opening a browser tab.

## Features
- **Over-The-Board 3D Perspective Table**: Carved oak frame, Ragnavoxel boxwood & ebony Staunton pieces, click-or-drag interaction, optional 2D flat view, flip board, promotion picker, and synthesized Web Audio wooden foley.
- **Ragnavoxel Humanity Model**:
  - **4 Opponents**: *Grandmaster Sigrid* (GM 2450–2550+), *GM Astrid (Sacrificer)* (high MBON daring), *IM Freja (Rapid)* (~2250), and *Sigrid the Weaver* (relaxed ~1850 club OTB).
  - **Live Physiology**: Real-time ECG heartbeat waveform (`bpm`), pupil dilation (`pupil_mm`), eye-gaze fixation tracking across the board (`gaze_sq`), natural blinking, and mood shifts (`calm`, `focused`, `intrigued`, `tense`, `confident`, `daring`).
  - **Spoken Inner Monologue & Account**: Faithful port of Ragnavoxel's `ChessMind::thoughtOf` / `accountOf`, optional Web Speech API voice commentary, MBON creative sacrifice detection, and full MultiPV + Vulkan 1.4 `evals/s` breakdown.
- **Ragnavoxel 3D Engine Scene Integration**: Also wired directly into `c:\code\lostvale` via `ChessScene.hpp` / `ChessScene.cpp` and `assets/scenes/chess_gm_otb.scene.toml` (`brain_engine = "rv_chess_vk.exe"`).
