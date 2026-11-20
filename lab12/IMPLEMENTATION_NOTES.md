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
7. Checked the Jetson: a USB PnP Sound Device appeared as card 0 device 0 and CSI camera 0 provided a 640x480 frame. Recording and measured results remain pending user readiness.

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
