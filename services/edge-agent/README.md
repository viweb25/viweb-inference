# Vision Studio Edge camera connector

This pilot sends selected JPEG frames to the Vision Studio API. It needs a reachable
server, one process per camera, and an RTSP stream over TCP or an OpenCV-compatible
USB webcam. The API performs inference and saves results. The separate
`python -m vi_edge` entry point remains a PLC simulation.

## Set up a camera

1. On the camera computer, install Python 3.11 or 3.12 and extract this package into
   a private folder. Open a terminal there. Create and activate a virtual environment.
   On Linux or macOS use `python3 -m venv .venv` then `source .venv/bin/activate`.
   On Windows PowerShell use `py -m venv .venv` then `.venv\\Scripts\\Activate.ps1`.
2. Run `python -m pip install -r requirements-camera.txt`.
3. In Vision Studio open Cameras and choose Add camera. Owners and admins can
   register, pair, configure and remove cameras. Operators can request captures.
   Workspace members can see the last snapshot and saved inspection results.
4. Choose RTSP or USB. Run the pairing command shown in Cameras. Use the HTTPS
   address of your own Vision Studio server. Localhost works only on the same host.
   Keep the camera on a trusted network. No inbound port is needed on the agent.
5. At the hidden prompt, enter the camera's full RTSP URL with any required credentials
   or its numeric USB index, usually 0. Enter the single-use code within ten minutes.
   The connector saves a device token and source in a local JSON file. Keep this
   plaintext file private, restrict Windows file permissions and exclude it from sync.
   Use Pair again to revoke an old token, then pair with a new filename.
6. Run the second command shown in Cameras. Leave it running. Wait for Online,
   choose Take snapshot and verify the correct view, especially after USB reconnects.
7. Open Settings, choose a published inspection and save. Use Inspect now to
   save a result. Optional automatic checks run at most once per interval of
   10 seconds or longer while connected. Set the interval to 0 to stop scheduling.
   A check already being processed can still finish. Re-select the program after
   publishing a different revision. An inspection error pauses automatic checks.

## Operation

The connector keeps the most recent decoded frame in memory. It waits for a new
frame after a request and attempts to reconnect after read failures. The server
keeps one latest snapshot per camera. Each inspection also saves a separate
image and result. Monitor storage and start in manual mode. A fixed interval can
count the same product repeatedly. Network delays and camera buffering affect
timing. This connector does not provide product tracking, machine control,
offline inference or guaranteed cycle times.

Stop with Ctrl+C. Remove the camera in Vision Studio to revoke its credentials
and delete the preview. Historical inspections remain. Delete unused local
configuration files on the camera computer.
