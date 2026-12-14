# Test Streams & Provenance

- **`urban_traffic_real.mp4`** (`640×360`, `30.00 FPS`, `1,206 frames`, `40.20 s`, `4.38 MiB` H.264 Main `yuv420p` `-movflags +faststart`, audio stripped):
  - **Composite Multi-Scenario Urban Benchmark Sequence** (assembled from three continuous real-world street segments so both Kalman MOT stability and multi-class diversity are stressed in a single deterministic loop):
    1. **0.0–16.6 s (`498 frames`) — Urban Driving Dashcam (KITTI / Karlsruhe):** `https://github.com/ultralytics/assets/releases/download/v0.0.0/kitti-inference-vid.mp4` — moving city intersection with cars, traffic lights, parked bicycles, and cyclists.
    2. **16.6–34.6 s (`540 frames`) — Dense Pedestrian & Vehicle Plaza (`OpenCV samples/vtest.avi`, PETS2009 S2.L1):** `https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi` — high-density pedestrians (`3–7` simultaneous `person` + `car` instances per frame).
    3. **34.6–40.2 s (`168 frames`) — Heavy Roadway & Transit Vehicles (ANPR street camera):** `https://github.com/ultralytics/assets/releases/download/v0.0.0/anpr-demo-video.mp4` — oncoming passenger cars and commercial truck/bus traffic.
  - **Scene Characteristics:** Continuous multi-second segments covering moving vehicles, crossing pedestrians, cyclists, and heavy transit vehicles — eliminating zero-object idle gaps while stressing both Dual-Core INT8 DPU throughput and ByteTrack ID persistence.
