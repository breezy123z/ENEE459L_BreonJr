# Lab 12 submission

The six required functions are implemented in clock_model.py and skew_calib.py. See IMPLEMENTATION_NOTES.md for steps, functions, live measurements, and their limits. The Jetson test log and non-audio capture evidence are under evidence/.

```bash
cd ~/ENEE459L/lab12
python3 -m unittest -v test_lab12.py
python3 0_clock.py live_capture/recording_take3.wav -o live_capture/clock_take3.json
python3 1_skew.py live_capture/recording_take3.wav -v live_capture/vision_take3.json --meta live_capture/meta_take3.json -o live_capture/calibration_take3.json
```

The live audio is stored on the Jetson and is not in this public branch. The calculated skew is provisional because the automatic matches have not been verified against five distinct physical impacts. Clock drift and cross-process agreement were not measured. The instructor sample recording has a malformed header and is rejected by the clock tool.

Branch: https://github.com/breezy123z/ENEE459L_BreonJr/tree/solution12/lab12

For the restarted three-knock capture, run `python3 align_take5.py` on the Jetson. Candidate pairs and limitations are saved in evidence/candidate_alignment_take5.json.
