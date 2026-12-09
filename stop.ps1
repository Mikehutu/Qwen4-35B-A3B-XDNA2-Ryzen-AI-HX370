# Cleanly stop trihelix.exe / zig-xdna.exe and release all RAM/CPU.
$procs = Get-Process -Name "trihelix", "zig-xdna" -ErrorAction SilentlyContinue
if ($procs) {
    $procs | Stop-Process -Force
    Write-Host "[recipe] Stopped TriHelix engine (PID: $($procs.Id -join ', '))."
} else {
    Write-Host "[recipe] TriHelix engine is not running."
}
