# Lab 12 status

The six required functions are implemented; seven test groups pass on the Jetson. A 15-second live capture was taken with user readiness and the audio file is valid. The audio remains outside the public repository for review.

The automatic detectors produced 15 audio peaks and 11 visual motion events; their five selected pairs are not verified as the five physical knocks. The calibration report is provisional and cannot substantiate a real sensor offset or final window choice. See IMPLEMENTATION_NOTES.md and evidence/ for the results and their limits.

The instructor-provided sample recording has an incomplete WAV header; the clock tool now rejects that file rather than producing a misleading duration. Run `python3 -m unittest -v test_lab12.py`; consult IMPLEMENTATION_NOTES.md for the commands, assumptions, and steps taken.

The user confirmed that about three knocks were audible on take 5. A timing-based candidate alignment is saved in evidence/candidate_alignment_take5.json and documented in IMPLEMENTATION_NOTES.md. Physical pairing remains unverified because the camera stream was not retained.
