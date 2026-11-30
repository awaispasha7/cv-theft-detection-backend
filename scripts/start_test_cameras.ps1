# Fake cameras for local testing: loops each video in -MediaDir as rtsp://localhost:8554/cam_N.
# Needs the `rtsp` container from docker/docker-compose.override.yml and ffmpeg on PATH.
# -NoLoop plays each file once. -Offsets 2.5,0,1 skips that many seconds of each file (file order)
# so the cameras start at the same footage moment (keyframe-accurate; loops restart at 0 s).
# Ctrl+C stops all streams.
# -Filter picks the files (default: the three *-detection.mp4 samples that configs/site.yaml expects as cam_1..3).
param([string]$MediaDir = "D:\CV-Theft-Detection\test-media", [string]$Filter = "*-detection.mp4",
      [switch]$NoLoop, [double[]]$Offsets = @())

$i = 0
$procs = Get-ChildItem $MediaDir -Filter $Filter | ForEach-Object {
  $off = if ($i -lt $Offsets.Count) { $Offsets[$i] } else { 0 }
  $loop = if ($NoLoop) { @() } else { @("-stream_loop", "-1") }
  $i++
  Write-Host "cam_$i <- $($_.Name) (from $off s)"
  Start-Process ffmpeg -NoNewWindow -PassThru -ArgumentList (@("-nostdin", "-loglevel", "error", "-re") + $loop + @(
    "-ss", "$off", "-i", "`"$($_.FullName)`"",
    "-c", "copy", "-f", "rtsp", "-rtsp_transport", "tcp", "rtsp://localhost:8554/cam_$i"))
}
try { $procs | Wait-Process } finally { $procs | Stop-Process -ErrorAction SilentlyContinue }
