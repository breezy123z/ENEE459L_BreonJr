"""Pair take 5's audio peaks to nearby motion times under a small-offset assumption."""
import json
from pathlib import Path
import main
import skew_calib as sc

p = Path('live_capture')
audio = main.extract_audio_blows_s(p / 'recording_take5.wav')
vision = main.load_vision_timestamps(str(p / 'vision_take5.json'), p / 'meta_take5.json')
remaining = set(range(len(vision)))
pairs = []
for t in audio:
    if not remaining:
        raise ValueError('Not enough vision events to pair with audio peaks.')
    j = min(remaining, key=lambda i: abs(vision[i] - t))
    remaining.remove(j)
    pairs.append({'audio_s': t, 'vision_s': vision[j],
                  'difference_audio_minus_vision_ms': (t - vision[j]) * 1000})
diffs = [item['audio_s'] - item['vision_s'] for item in pairs]
cal = sc.calibration(diffs)
result = {
    'method': 'Nearest unused visual event to each of the three strongest detected audio peaks, assuming small offset; no retained video for independent identification.',
    'assumption_and_limit': 'These are time-based candidate pairs, not visually confirmed physical impacts. Audio times are quantized to 100 ms. Audio start is process-launch time; camera capture time is estimated.',
    'pairs': pairs,
    'calibration': cal,
    'window_check': sc.window_covers_residual(.1, cal['residual_ms']),
    'coverage_geometry': sc.coverage_knee(100, 33.333),
    'sample_count': len(pairs),
}
output = p / 'candidate_alignment_take5.json'
output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(f'Saved {output}')
