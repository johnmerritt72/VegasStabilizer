; Inno Setup script for Film Stabilizer (OFX stabilizer plugin for VEGAS Pro).
; Build it with build-installer.ps1 in the repo root, which builds the plugin
; first and passes the version and the VC++ redistributable to bundle.
; Output: dist\FilmStabilizerSetup-<version>.exe
;
; Installs:
;   OFX bundle  -> C:\Program Files\Common Files\OFX\Plugins\FilmStabilizer.ofx.bundle
;   VC++ 2015-2022 runtime (x64), only if missing or older than the one the plugin was built with
;   Uninstaller -> C:\Program Files\Film Stabilizer

#ifndef AppVersion
  #define AppVersion "0.0"
#endif
#ifndef VcRedist
  #error Pass /DVcRedist=<path to vc_redist.x64.exe> (build-installer.ps1 does this)
#endif
#ifndef VcMajor
  #define VcMajor "14"
#endif
#ifndef VcMinor
  #define VcMinor "0"
#endif
#ifndef VcBld
  #define VcBld "0"
#endif
#define Root AddBackslash(SourcePath) + ".."

[Setup]
AppId={{D9E7D928-821C-495D-AA0B-337E4E7F620E}
AppName=Film Stabilizer for VEGAS Pro
AppVersion={#AppVersion}
AppVerName=Film Stabilizer {#AppVersion} for VEGAS Pro
AppPublisher=John Merritt
DefaultDirName={commonpf64}\Film Stabilizer
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=yes
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#Root}\dist
OutputBaseFilename=FilmStabilizerSetup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
LicenseFile={#Root}\LICENSE
UninstallDisplayName=Film Stabilizer for VEGAS Pro
CloseApplications=yes
RestartApplications=no
VersionInfoVersion={#AppVersion}
VersionInfoDescription=Film Stabilizer for VEGAS Pro setup

[Files]
Source: "{#Root}\build\bundle\FilmStabilizer.ofx.bundle\*"; DestDir: "{commoncf64}\OFX\Plugins\FilmStabilizer.ofx.bundle"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Root}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Root}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
; Extracted and run by the code below only when the runtime needs installing.
Source: "{#VcRedist}"; DestName: "vc_redist.x64.exe"; Flags: dontcopy

[Messages]
FinishedLabel=Film Stabilizer is installed.%n%nStart VEGAS Pro and apply Film Stabilizer as a Media FX (right-click the clip in Project Media). If it isn't listed, hold Ctrl+Shift while VEGAS starts and choose "Delete all cached application data".

[Code]
const
  VegasRunningMsg = 'VEGAS Pro is running. Close it, then click Retry.';
  VcKey = 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64';

var
  RestartNeeded: Boolean;

function VegasIsRunning(): Boolean;
var
  Locator, Service, Procs: Variant;
begin
  Result := False;
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\CIMV2');
    { VEGAS executables are named vegas150.exe, vegas230.exe, ... }
    Procs := Service.ExecQuery('SELECT ProcessId FROM Win32_Process WHERE Name LIKE ''vegas[0-9]%.exe''');
    Result := Procs.Count > 0;
  except
    Result := False;
  end;
end;

function WaitForVegasClosed(): Boolean;
begin
  Result := True;
  while VegasIsRunning() do
    if SuppressibleMsgBox(VegasRunningMsg, mbError, MB_RETRYCANCEL, IDCANCEL) = IDCANCEL then
    begin
      Result := False;
      Exit;
    end;
end;

{ True if the VC++ runtime recorded under RootKey is at least the version
  the plugin was built with. }
function VcRuntimeOkIn(RootKey: Integer): Boolean;
var
  Installed, Major, Minor, Bld: Cardinal;
begin
  Result := False;
  if not RegQueryDWordValue(RootKey, VcKey, 'Installed', Installed) or (Installed <> 1) then Exit;
  if not RegQueryDWordValue(RootKey, VcKey, 'Major', Major) then Exit;
  if not RegQueryDWordValue(RootKey, VcKey, 'Minor', Minor) then Exit;
  if not RegQueryDWordValue(RootKey, VcKey, 'Bld', Bld) then Exit;
  if Major <> {#VcMajor} then
    Result := Major > {#VcMajor}
  else if Minor <> {#VcMinor} then
    Result := Minor > {#VcMinor}
  else
    Result := Bld >= {#VcBld};
end;

function VcRuntimeNeeded(): Boolean;
begin
  Result := not (VcRuntimeOkIn(HKLM64) or VcRuntimeOkIn(HKLM32));
end;

procedure InstallVcRuntime();
var
  ResultCode: Integer;
begin
  WizardForm.StatusLabel.Caption := 'Installing the Microsoft Visual C++ runtime...';
  ExtractTemporaryFile('vc_redist.x64.exe');
  if not Exec(ExpandConstant('{tmp}\vc_redist.x64.exe'), '/install /quiet /norestart', '',
              SW_HIDE, ewWaitUntilTerminated, ResultCode) then
    ResultCode := -1;
  Log('vc_redist.x64.exe exit code: ' + IntToStr(ResultCode));
  case ResultCode of
    0, 1638: ;                            { installed / a newer one is already there }
    1641, 3010: RestartNeeded := True;    { installed, restart required }
  else
    SuppressibleMsgBox('The Microsoft Visual C++ runtime could not be installed (code ' + IntToStr(ResultCode) + ').' + #13#10#13#10 +
      'Film Stabilizer needs it. Download and run "vc_redist.x64.exe" from ' +
      'https://aka.ms/vs/17/release/vc_redist.x64.exe, then start VEGAS Pro.',
      mbError, MB_OK, IDOK);
  end;
end;

function InitializeSetup(): Boolean;
begin
  Result := WaitForVegasClosed();
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and VcRuntimeNeeded() then
    InstallVcRuntime();
end;

function NeedRestart(): Boolean;
begin
  Result := RestartNeeded;
end;

function InitializeUninstall(): Boolean;
begin
  Result := WaitForVegasClosed();
end;
