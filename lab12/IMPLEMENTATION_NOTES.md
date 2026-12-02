# Lab 12 implementation notes

## Objective

Align audio and camera events using timestamps, estimate their residual timing disagreement, and choose an event matching window. The assignment requires six functions across clock_model.py and skew_calib.py.

## Steps taken

1. Fetched instructor commit b690e05; created solution12 from solution11 and merged lab12. Preserved the original starter in Git and ../lab12-original.tar.
2. Read the supplied assignment and the instructor README.
3. Implemented the six specified functions below using the provided finite/positive validators.
4. Added 0_clock.py and 1_skew.py as thin entry points for the commands in the README; those files were absent from the instructor starter.
5. Added test_lab12.py for piecewise coverage boundaries, symmetry and monotonicity, tie cases, timing order, invalid numbers, and matching-window boundaries.
6. Tested the six functions locally; all seven test groups passed.
7. Checked the Jetson: a USB PnP Sound Device appeared as card 0 device 0 and CSI camera 0 provided a 640x480 frame. With user readiness, recorded live camera events and microphone audio. The initial take failed, the next was quiet at 0% gain, and take 3 completed after setting gain to 75%.

| Function | Purpose |
|---|---|
| quantisation_floor | Computes worst-case and RMS grid skew; identifies the grid contributing most variance. |
| stamp_triple | Validates capture <= available <= decided and reports queue, processing and total time. |
| clock_agreement_ms | Finds the maximum difference between paired finite clock readings. |
| window_covers_residual | Compares a matching half-window against residual skew and reports coverage and 2x margin. |
| coverage | Calculates modeled coverage for independent uniform audio/video grid errors over the plateau, sloped and saturated regions. |
| coverage_knee | Finds the transition and full-coverage half-widths and coverage at the first transition. |

Other functions in the original files were supplied. Coverage depends on an independent-uniform-grid model; it is not a measured guarantee for a particular recording. Comparing two readings taken one after another also includes scheduling and read delay and cannot by itself prove clock identity.

## Capture caveats

The supplied capture_av.py estimates frame capture time as one frame interval before the OpenCV grab returns; it is not a sensor-exposure hardware timestamp. Its audio start is stamped immediately before launching arecord rather than at the first captured sample, so process startup is included as uncertainty. Treat the resulting skew as a practical estimate, not proof of precise synchronization. The starter's default ladder rung values and any report using nominal elapsed time are modeled assumptions rather than direct timing or clock-drift measurements.

For live data use new filenames, preserving instructor recording.wav, vision_events.json, capture_meta.json and example reports. Record five clearly visible, audible taps during 15 seconds with time between impacts. Do not publish personal audio without reviewing it.

## Live run, verification, and limitations

All seven test groups passed on the Jetson in 0.003 seconds. The supplied sample calibration reproduced calibration_output.json exactly before the WAV validation fix. Its recording.wav has a RIFF header claiming far more audio than the file contains, so the clock report now refuses that malformed file instead of reporting a 67,108-second recording. This is an instructor sample defect, not a real board measurement.

The real 15-second take 3 is a complete 16 kHz mono WAV (240,000 frames), recorded using ALSA plughw:0,0 after increasing Mic capture gain from 0% to 75%. It was saved on the Jetson as live_capture/recording_take3.wav, and a local copy is outside the repository at ../lab12-recording-take3.wav for review. Audio was not published in the repository. Vision events and non-audio reports are saved in evidence/.

The automatic audio detector produced 15 peaks and the camera detector produced 11 motion events. The automatic matcher selected 5 pairs with mean skew -1545.558 ms and maximum residual 147.373 ms; the 100 ms half-window did not cover that residual. These are provisional outputs only: several selected detections occur about 0.3 seconds apart, inconsistent with five separated knocks, and the matcher did not verify physical event identity. Do not present the computed skew as a valid measured sensor offset without independently identifying matching impacts. The modeled grid floor at 100 ms hop and 30 fps is worst-case 66.667 ms and RMS 30.429 ms under the independent uniform-grid model.

Capture timestamp is estimated from frame availability minus an assumed frame interval; audio start precedes arecord startup. The metadata wall duration includes launch and shutdown overhead, not exact first-to-last-sample capture time. Do not use it to claim sample-clock drift. The clock report now uses null for unmeasured elapsed-time-derived rates and cross-process clock agreement rather than treating nominal duration or identical synthetic timestamps as measurements. Its latency ladders and example stamp triple are provided model assumptions.

The captured audio has not been validated by an independent listener or annotated ground truth. For a reliable physical calibration, listen to the recording and independently mark the five audible impacts and corresponding camera onsets, or repeat with stronger audio and a clearer visual cue; then pair those verified events one-to-one. Leave the 0.1-second window verdict provisional until then.

## Three-knock take 5, December 2

User indicated only three knocks were probably audible. The 30-second recording had three strong detected audio peaks at 0.9, 2.0 and 3.2 seconds (quantized to the 100 ms audio hop) and 25 camera-motion detections. The supplied automatic histogram matcher chose vision events about 0.6 seconds later, but with only three peaks and many motion events that matching is ambiguous.

For a candidate small-offset alignment, align_take5.py instead selects the nearest unused motion timestamp for each audio peak. The pairs are (0.900, 0.963612), (2.000, 2.065294), and (3.200, 3.231376) seconds, audio then vision. Audio-minus-vision differences are -63.612, -65.294, and -31.376 ms. Their mean is -53.427 ms; subtracting that mean leaves a maximum absolute residual of 22.051 ms. The existing function reports a 100 ms half-window covers these candidate residuals with a 4.535x margin.

This is a small-offset assumption, not proof of correct event association: no video frames were retained, hand motion can trigger multiple vision events, startup timing and camera capture are estimated, and the alternative automatic pairing also fits the data. Three samples and 100 ms audio quantization cannot justify a precise physical clock offset. Keep this calibration provisional until the events are independently verified. Reports and inputs excluding audio are in evidence/. Take 5 audio remains on the Jetson at live_capture/recording_take5.wav and locally outside the repository.

Reproduce on the Jetson: `cd ~/ENEE459L/lab12 && python3 align_take5.py`. The original automatic result is retained separately as evidence/calibration_take5.json.
