; Inno Setup script for Dollar Detective (Windows installer).
; Packages the PyInstaller onedir (dist\DollarDetective\) into a setup .exe
; with Start-menu + optional desktop shortcuts and an uninstaller.
; Build (in CI): ISCC /DMyAppVersion=1.4.0 installer\DollarDetective.iss

#define MyAppExeName "DollarDetective.exe"
#ifndef MyAppVersion
  #define MyAppVersion "0.0.0"
#endif
; Edition tags let a second build (e.g. CUDA) install alongside the default one.
; Defaults are empty, so a plain build is byte-for-byte the same as before.
;   EditionTag  -> filename/dir suffix, e.g. "-cuda"
;   EditionName -> display suffix, e.g. " (CUDA)"
#ifndef EditionTag
  #define EditionTag ""
#endif
#ifndef EditionName
  #define EditionName ""
#endif
#define MyAppName "Dollar Detective" + EditionName

[Setup]
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher=Paul Barros
DefaultDirName={autopf}\DollarDetective{#EditionTag}
DefaultGroupName={#MyAppName}
UninstallDisplayName={#MyAppName}
UninstallDisplayIcon={app}\{#MyAppExeName}
; Installer's own icon (the app exe already carries the icon via PyInstaller).
SetupIconFile=..\assets\icon.ico
; Paths are relative to this .iss file (installer/), so reach up to the repo root.
OutputDir=..\dist
OutputBaseFilename=DollarDetective-{#MyAppVersion}{#EditionTag}-setup
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
; Per-user install: no admin/UAC prompt, and the install dir is writable.
PrivilegesRequired=lowest
WizardStyle=modern
DisableProgramGroupPage=yes
; Show the "Select Destination Location" page so users can choose the install dir.
DisableDirPage=no

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"

[InstallDelete]
; Remove the bundled pattern library BEFORE copying the new one, so pattern
; folders dropped between versions don't linger as orphaned libraries. This is
; what left a stale "Essentials" group on updated installs, and it matters more
; for the single-core flatten (which removes the Nicks and Green Guide folders).
; Bundled patterns are read-only and fully replaced each build; USER patterns
; live in the per-user data dir and are NOT touched by this.
Type: filesandordirs; Name: "{app}\_internal\patterns"
Type: filesandordirs; Name: "{app}\patterns"
; Remove the previously-shipped Green Guide bundle from updated installs (it is no
; longer distributed). Already-imported user copies live in the per-user data dir
; and are not touched.
Type: files; Name: "{app}\Green Guide Library.ddpat"

[Files]
Source: "..\dist\DollarDetective\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Leftover stash from an update whose rescue never ran (see [Code]).
Type: filesandordirs; Name: "{app}\pattern_rescue"

[Code]
(* Before [InstallDelete] wipes the old bundled patterns, move them aside so the
  app can rescue USER patterns that v1.17.0 and earlier wrongly saved into the
  install folder (New Library..., or saving into a library/"core").
  The app (dollar_detective/pattern_rescue.py) copies the user's patterns from
  {app}\pattern_rescue\<n> into the per-user data dir on its next launch, then
  deletes the stash. An existing, not-yet-processed stash is kept, never
  overwritten: newer versions no longer write into the bundle, so the first
  stash is the one that matters. *)
procedure StashOldPatterns(const Src, Slot: String);
var
  Dest: String;
begin
  if not DirExists(Src) then
    Exit;
  Dest := ExpandConstant('{app}\pattern_rescue\') + Slot;
  if DirExists(Dest) then
    Exit;
  ForceDirectories(ExpandConstant('{app}\pattern_rescue'));
  if not RenameFile(Src, Dest) then
    Log('Could not stash ' + Src + ' for pattern rescue');
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
  begin
    StashOldPatterns(ExpandConstant('{app}\_internal\patterns'), '1');
    StashOldPatterns(ExpandConstant('{app}\patterns'), '2');
  end;
end;
