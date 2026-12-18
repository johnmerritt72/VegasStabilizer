# Film Stabilizer for VEGAS Pro

An OpenFX stabilizer for 8mm film scans, built for VEGAS Pro 23.

- Tracks the **background**, not people moving close to the lens.
- Detects **splices** and stabilizes each scene separately.
- **Show borders** (strongest stabilization) or **zoom in to hide borders** per scene.
- Stabilizes position, **rotation** and zoom.
- Hides the **overscan** (gate edges, the strip of the neighbouring frame).

## Using it in VEGAS

1. Close VEGAS and run the setup exe (see [Installer for other PCs](#installer-for-other-pcs)),
   or on the build PC `tools\install.ps1` (asks for administrator rights).
2. Start VEGAS. Apply **Film Stabilizer** as a **Media FX**: right-click the clip in
   Project Media → Media FX, or select the event and use Tools → Video → Media FX.
   Media FX is recommended: the analysis then refers to the source file, so trimming
   events on the timeline never invalidates it. Event FX also works, but re-analyze
   if you trim the start of the event.
3. Click **Analyze clip** and wait for the progress bar. The Status line then shows
   the frame count, number of scenes and how many frames were tracked.
4. Adjust the settings; they apply instantly without re-analyzing:

| Setting | Default | What it does |
|---|---|---|
| Smoothing (seconds) | 0.5 | Time window the camera motion is averaged over. Larger = calmer pans, bigger borders. |
| Max correction (%) | 15 | Furthest the picture may be moved, as % of its size. Beyond that the picture follows the camera instead of leaving the screen. 100 = no limit. |
| Stabilize rotation | on | Correct camera roll. |
| Stabilize zoom | on | Correct scale changes. |
| Borders | Show borders | Or zoom in to hide them (one fixed zoom per scene). |
| Hide overscan | on | Black out everything outside the film picture. |
| Transparent borders | off | Transparent instead of black, e.g. to put a blurred copy underneath. |

The analysis is stored in the project (.veg), so it survives saving and reopening.

Troubleshooting: a log is written to `%TEMP%\FilmStabilizer.log`. If the plugin
doesn't appear after installing, restart VEGAS while holding **Ctrl+Shift** and
choose to delete the cached application data, which forces a plugin rescan.

## Building

Requires Visual Studio 2022 (C++), CMake and git. Dependencies live in `external/`:

```powershell
git clone --depth 1 --branch 4.14.0 https://github.com/opencv/opencv.git external/opencv
git clone --depth 1 --branch OFX_Release_1.5.1 https://github.com/AcademySoftwareFoundation/openfx.git external/openfx
# static OpenCV with only the modules needed
cmake -S external/opencv -B external/opencv-build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_INSTALL_PREFIX=external/opencv-install -DBUILD_SHARED_LIBS=OFF `
  -DBUILD_LIST="core,imgproc,video,calib3d" -DWITH_IPP=OFF -DWITH_OPENCL=OFF `
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_opencv_apps=OFF
cmake --build external/opencv-build --config Release --target INSTALL
# plugin, core and test tool
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Output: `build\bundle\FilmStabilizer.ofx.bundle` (the plugin) and
`build\Release\fs_cli.exe`, a command-line tool that runs the same code on a
video file through ffmpeg:

```powershell
build\Release\fs_cli.exe in.mp4 out.mp4 [--smooth 0.5] [--border show|zoom] [--no-rot] [--no-zoom]
```

## Installer for other PCs

To make a single setup file you can give to anyone:

```powershell
winget install JRSoftware.InnoSetup   # once
.\build-installer.ps1                 # builds Release, then packages it
```

Output: `dist\FilmStabilizerSetup-<version>.exe` (version from `kVersionMajor/kVersionMinor`
in `src/ofx/film_stabilizer_ofx.cpp`; bump it before each release so upgrades replace
the old version cleanly). On the other PC, close VEGAS and run the setup. It installs
the plugin into `C:\Program Files\Common Files\OFX\Plugins\` and adds an uninstaller
to *Settings › Apps*. Use `-SkipBuild` to package the existing build without rebuilding.

The plugin uses the DLL version of the Visual C++ runtime (as the static OpenCV build
does), so the setup also contains `vc_redist.x64.exe` from the Visual Studio that
compiled the plugin. It runs it only if the PC's runtime is missing or older. The
setup exe is unsigned, so Windows SmartScreen shows "Windows protected your PC" when
it's downloaded; click *More info › Run anyway*.

## License

MIT, see [LICENSE](LICENSE). The plugin binary also contains code from
[OpenCV](https://github.com/opencv/opencv) (Apache 2.0) and the
[OpenFX](https://github.com/AcademySoftwareFoundation/openfx) support library
(BSD 3-Clause), which are fetched separately and keep their own licenses.

## Layout

- `src/core` – analysis, smoothing and warping (OpenCV only, no OFX)
- `src/ofx` – the VEGAS/OpenFX plugin
- `src/cli` – command-line test harness
- `tools/install.ps1` – installs the built plugin on this PC
- `installer/FilmStabilizer.iss` – Inno Setup script for the setup exe
- `build-installer.ps1` – builds the plugin and compiles the setup exe into `dist\`
- `prototype` – the Python prototype and measuring tools (`patch_jitter.py` is the
  independent stability measure: it follows a fixed background patch)
