"""Check missing/reused S4q reference dispatch without rerunning large solves."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway import ground_gaussian_full_b as gaussian  # noqa: E402
from ray_wave_oneway import ground_localized_full_b as localized  # noqa: E402
from ray_wave_oneway import ground_localized_references as references  # noqa: E402


def main():
    with tempfile.TemporaryDirectory(dir=localized.OUT.parent) as temporary:
        root = Path(temporary)
        gaussian_dir = root/"gaussian"
        gaussian_dir.mkdir()

        def fake_gaussian(case):
            (gaussian_dir/"summary.json").write_text("{}", encoding="utf-8")

        with patch.object(localized, "GAUSSIAN_OUT", gaussian_dir), \
                patch.object(gaussian, "run_gaussian_background", side_effect=fake_gaussian) as make_gaussian:
            localized._ensure_gaussian_reference(object())
            localized._ensure_gaussian_reference(object())
            assert make_gaussian.call_count == 1

        def fake_wide(root, *args):
            out = root/"s4q_domain_probe_180km_n33_m67"
            out.mkdir()
            (out/"summary.json").write_text("{}", encoding="utf-8")
            (out/"feedback_field.npz").write_bytes(b"placeholder")

        def fake_resolution(root, *args):
            out = root/"s4q_resolution_probe_150km"
            out.mkdir()
            (out/"summary.json").write_text("{}", encoding="utf-8")

        with patch.object(references, "generate_wide_reference", side_effect=fake_wide) as make_wide, \
                patch.object(references, "generate_resolution_reference", side_effect=fake_resolution) as make_resolution:
            references.ensure_reference_artifacts(root, None, None, None, None)
            references.ensure_reference_artifacts(root, None, None, None, None)
            assert make_wide.call_count == 1 and make_resolution.call_count == 1
    print("missing Gaussian, wide and resolution dependencies dispatch once: PASS")
    print("existing dependency files reused: PASS")

    case, config = localized.GroundPeriodicCase(), localized.LocalizedCase()
    rx, direct_h, _ = localized._gaussian_reference(case)
    localized._load_reference_probes(case, config, rx, direct_h)
    try:
        localized._load_reference_probes(case, replace(config, irregularity_fraction=.06), rx, direct_h)
    except ValueError:
        print("real reference contract matches and changed irregularity is rejected: PASS")
    else:
        raise AssertionError("an incompatible physical contract was accepted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
