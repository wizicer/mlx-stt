# Regenerate from the repository root with: cd docs/assets && vhs mlx-stt-demo.tape
# Requires mlx-stt, python3, ffmpeg, and macOS `say` with a Chinese voice (Tingting).
Output mlx-stt-demo.gif

Require mlx-stt
Require python3
Require ffmpeg
Require say

Set Shell "zsh"
Set FontFamily "Menlo"
Set FontSize 22
Set Width 1200
Set Height 700
Set TypingSpeed 35ms
Set Framerate 30
Set PlaybackSpeed 1

Hide
Type "sh make_demo_audio.sh" Enter
Sleep 3s
Show

Type "mlx-stt transcribe demo.wav -o result.json --align --verbose" Sleep 300ms Enter
Sleep 9s

Type "python3 show_result.py result.json" Sleep 300ms Enter
Sleep 5s

Hide
Type "rm -f demo.wav result.json" Enter
Sleep 300ms
