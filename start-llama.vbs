' Starts THIS installation's llama-server in the background (no window) and opens the web UI.
Option Explicit

Dim fso, sh, here, batPath, pyScript, pyExe, cmdLine, rc, errNum, errDesc
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh  = CreateObject("WScript.Shell")
here     = fso.GetParentFolderName(WScript.ScriptFullName)
batPath  = here & "\start-llama-silent.bat"
pyScript = here & "\llm-add.py"

If Not fso.FileExists(batPath) Then
    sh.Popup "start-llama-silent.bat was not found in:" & vbCrLf & here, 0, "llama", 16
    WScript.Quit 1
End If
If Not fso.FileExists(pyScript) Then
    sh.Popup "llm-add.py was not found in:" & vbCrLf & here, 0, "llama", 16
    WScript.Quit 1
End If

' 0 = hidden window, True = wait until llama-server starts (or reports an error immediately).
' Double outer quotes satisfy cmd.exe /c quote-stripping rules for paths with spaces or '&'.
rc = sh.Run("cmd.exe /d /c """"" & batPath & """""", 0, True)
If rc <> 0 Then
    sh.Popup "llama-server failed to start." & vbCrLf & vbCrLf & _
             "Check llama-server.log in:" & vbCrLf & here & vbCrLf & _
             "(and that Python is installed in python-exe.txt or PATH)", 0, "llama", 48
    WScript.Quit rc
End If

pyExe = ResolvePython(fso, sh, here)
If Len(pyExe) = 0 Then
    sh.Popup "Could not run Python (not found in python-exe.txt or PATH)." & vbCrLf & vbCrLf & _
             "Check that Python is installed (re-run install.bat or add Python to PATH).", 0, "llama", 16
    WScript.Quit 1
End If

If LCase(Right(pyExe, 4)) = ".bat" Or LCase(Right(pyExe, 4)) = ".cmd" Then
    cmdLine = "cmd.exe /d /c """"" & pyExe & """ """ & pyScript & """ --wait-open"""
Else
    cmdLine = """" & pyExe & """ """ & pyScript & """ --wait-open"
End If

' Waits until the server answers, then opens the browser. Exit code 0 = opened.
' (Remove these lines if you do not want the browser to open automatically.)
On Error Resume Next
rc = sh.Run(cmdLine, 0, True)
errNum = Err.Number
errDesc = Err.Description
On Error GoTo 0

If errNum <> 0 Then
    sh.Popup "Could not run Python (" & errDesc & ")." & vbCrLf & vbCrLf & _
             "Check that Python is installed (re-run install.bat or add Python to PATH).", 0, "llama", 16
    WScript.Quit 1
ElseIf rc <> 0 Then
    sh.Popup "llama-server did not answer." & vbCrLf & vbCrLf & _
             "Check llama-server.log in:" & vbCrLf & here, 0, "llama", 48
    WScript.Quit rc
End If

Function TrimWhitespace(s)
    Dim i, j, ch
    If IsNull(s) Then
        TrimWhitespace = ""
        Exit Function
    End If
    s = CStr(s)
    If Len(s) > 0 Then
        If Left(s, 1) = ChrW(&HFEFF) Then s = Mid(s, 2)
    End If
    i = 1
    Do While i <= Len(s)
        ch = Mid(s, i, 1)
        If ch = " " Or ch = vbTab Or ch = vbCr Or ch = vbLf Then
            i = i + 1
        Else
            Exit Do
        End If
    Loop
    j = Len(s)
    Do While j >= i
        ch = Mid(s, j, 1)
        If ch = " " Or ch = vbTab Or ch = vbCr Or ch = vbLf Then
            j = j - 1
        Else
            Exit Do
        End If
    Loop
    If j < i Then
        TrimWhitespace = ""
    Else
        TrimWhitespace = Mid(s, i, j - i + 1)
    End If
End Function

Function ReadFirstLineUtf8(fso, filePath)
    Dim stm, txt, pos, ts, loaded
    ReadFirstLineUtf8 = ""
    If Not fso.FileExists(filePath) Then Exit Function

    txt = ""
    loaded = False
    On Error Resume Next
    Set stm = CreateObject("ADODB.Stream")
    If Err.Number = 0 Then
        stm.Type = 2
        stm.Charset = "utf-8"
        stm.Open
        stm.LoadFromFile filePath
        If Err.Number = 0 Then
            txt = stm.ReadText(-1)
            If Err.Number = 0 Then loaded = True
        End If
        stm.Close
        Set stm = Nothing
    End If
    If Not loaded Then
        Err.Clear
        Set ts = fso.OpenTextFile(filePath, 1, False)
        If Err.Number = 0 Then
            If Not ts.AtEndOfStream Then txt = ts.ReadLine
            ts.Close
        End If
        Set ts = Nothing
    End If
    Err.Clear
    On Error GoTo 0

    If Len(txt) = 0 Then Exit Function
    pos = InStr(1, txt, vbLf, vbBinaryCompare)
    If pos > 0 Then txt = Left(txt, pos - 1)
    pos = InStr(1, txt, vbCr, vbBinaryCompare)
    If pos > 0 Then txt = Left(txt, pos - 1)
    ReadFirstLineUtf8 = TrimWhitespace(txt)
End Function

Function ResolvePython(fso, sh, here)
    Dim pinPath, candidate, pinExists, pathEnv, dirs, d, dirPath, exts, ext, fullPath, isFile
    ResolvePython = ""

    pinPath = here & "\python-exe.txt"
    candidate = ReadFirstLineUtf8(fso, pinPath)
    If Len(candidate) >= 2 Then
        If Left(candidate, 1) = """" And Right(candidate, 1) = """" Then
            candidate = TrimWhitespace(Mid(candidate, 2, Len(candidate) - 2))
        End If
    End If
    If Len(candidate) > 0 Then
        pinExists = False
        On Error Resume Next
        pinExists = fso.FileExists(candidate)
        If Err.Number <> 0 Then pinExists = False
        Err.Clear
        On Error GoTo 0
        If pinExists Then
            ResolvePython = candidate
            Exit Function
        End If
    End If

    On Error Resume Next
    pathEnv = sh.Environment("PROCESS")("PATH")
    If Err.Number <> 0 Then
        Err.Clear
        pathEnv = ""
    End If
    On Error GoTo 0

    If Len(pathEnv) = 0 Then Exit Function
    exts = Array(".exe", ".cmd", ".bat", ".com")
    dirs = Split(pathEnv, ";")
    For Each d In dirs
        dirPath = TrimWhitespace(d)
        If Len(dirPath) >= 2 Then
            If Left(dirPath, 1) = """" And Right(dirPath, 1) = """" Then
                dirPath = TrimWhitespace(Mid(dirPath, 2, Len(dirPath) - 2))
            End If
        End If
        If Len(dirPath) > 0 Then
            On Error Resume Next
            dirPath = sh.ExpandEnvironmentStrings(dirPath)
            Err.Clear
            For Each ext In exts
                isFile = False
                candidate = fso.BuildPath(dirPath, "python" & ext)
                If Err.Number = 0 Then
                    fullPath = fso.GetAbsolutePathName(candidate)
                    If Err.Number = 0 Then
                        If InStr(1, fullPath, "\WindowsApps\", vbTextCompare) = 0 Then
                            isFile = fso.FileExists(fullPath)
                            If Err.Number <> 0 Then isFile = False
                        End If
                    End If
                End If
                Err.Clear
                If isFile Then
                    On Error GoTo 0
                    ResolvePython = fullPath
                    Exit Function
                End If
            Next
            On Error GoTo 0
        End If
    Next
End Function
