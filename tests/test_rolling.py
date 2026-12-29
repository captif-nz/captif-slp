import numpy as np
import pandas as pd
import pytest

from captif_slp import Reading
from captif_slp.slp import apply_slope_correction, calculate_msd


def make_reading(start=0):
    heights = np.zeros(102)
    heights[[0, 50, 101]] = [1, 2, 3]
    trace = pd.DataFrame(
        {"relative_height_mm": heights, "dropout": False, "spike": False},
        index=pd.Index(np.arange(start, start + len(heights)), name="distance_mm"),
    )
    return Reading(
        meta={"site": "test"},
        trace=trace,
        resampled_trace=trace.copy(),
        resampled_sample_spacing_mm=1,
        segment_length_mm=100,
        evaluation_length_m=1,
        alpha=3,
    )


def test_rolling_mpd_includes_every_complete_window():
    reading = make_reading()
    assert len(reading.msd()) == 1

    # In the first window the two peaks are 1 and 2. The peak at 50 mm
    # moves into the first half as the window advances by one sample.
    expected = [1.5 - 0.03, 1 - 0.02, 2.5 - 0.05]
    windows = reading.msd(rolling=True)
    assert [w["segment_no"] for w in windows] == [0, 1, 2]
    assert [w["msd"] for w in windows] == pytest.approx(expected)
    result = reading.mpd(rolling=True, include_meta=True)
    assert result["mpd"] == pytest.approx(np.mean(expected))
    assert result["valid_segments"] == 3
    assert result["site"] == "test"
    assert len(reading.msd()) == 1


def test_rolling_validity_uses_original_dropouts_and_resampled_spikes():
    reading = make_reading(start=1)
    reading.trace = pd.DataFrame({"dropout": False}, index=np.arange(0, 102.5, 0.5))
    reading.trace.loc[0, "dropout"] = True
    reading.allowed_dropout_percent = 0
    # Only the final window has more than 5% spikes.
    reading.resampled_trace.loc[97:, "spike"] = True
    windows = reading.msd(rolling=True)
    assert [w["valid"] for w in windows] == [False, True, False]
    result = reading.mpd(rolling=True)
    assert result["valid_segments"] == 1
    assert result["mpd"] == pytest.approx(0.98)


@pytest.mark.parametrize("n_samples", [200, 202, 1224])
def test_rolling_spot_correction_does_not_modify_overlapping_windows(n_samples):
    # Include a single window and a partial final batch of one window.
    distances = np.arange(n_samples) * 0.5
    n_windows = n_samples - 200 + 1
    trace = pd.DataFrame(
        {"distance_mm": distances, "relative_height_mm": np.sin(distances / 4)}
    )
    reading = Reading.from_trace(trace, divide_segments=False)
    original = reading.resampled_trace.copy()
    expected = [
        calculate_msd(
            apply_slope_correction(original.iloc[i : i + 200].copy()),
            divide_segment=False,
        )
        for i in range(n_windows)
    ]
    windows = reading.msd(rolling=True)
    assert [w["msd"] for w in windows] == pytest.approx(expected)
    result, _ = reading.result(rolling=True)
    assert result["valid_segments"] == n_windows
    assert result["mpd"] == pytest.approx(np.mean(expected))
    pd.testing.assert_frame_equal(reading.resampled_trace, original)


def test_rolling_evaluation_lengths_use_the_window_start():
    result = make_reading(start=999).mpd(rolling=True)
    assert list(result["distance_m"]) == [1, 2]
    assert list(result["valid_segments"]) == [1, 2]


def test_rolling_rejects_explicit_bins_and_incomplete_windows():
    reading = make_reading()
    reading.segment_bins = [0, 50, 100]
    with pytest.raises(ValueError, match="segment_bins"):
        reading.mpd(rolling=True)
    reading.segment_bins = None
    reading.segment_length_mm = 103
    with pytest.raises(ValueError, match="complete"):
        reading.mpd(rolling=True)


def test_rolling_rejects_fractional_sample_counts_and_gaps():
    reading = make_reading()
    reading.resampled_sample_spacing_mm = 0.75
    with pytest.raises(ValueError, match="whole number"):
        reading.mpd(rolling=True)
    reading.resampled_sample_spacing_mm = 1
    reading.resampled_trace = reading.resampled_trace.drop(index=50)
    with pytest.raises(ValueError, match="uniformly spaced"):
        reading.mpd(rolling=True)
