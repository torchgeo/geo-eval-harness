import pytest
import torch

from geo_eval_harness.datasets.pastis import PASTIS
from geo_eval_harness.temporal import COMPOSITORS, TemporalSeries


def test_series_hook_is_opt_in():
    from geo_eval_harness.datasets import get_bench_dataset_class

    bench = get_bench_dataset_class("burn_scars")()
    assert not bench.supports_series
    with pytest.raises(NotImplementedError, match="burn_scars"):
        bench.get_series_dataset("train")


def test_train_sample_holds_every_s2_acquisition(geobench_v2_root):
    bench = PASTIS()
    bands = ("b04", "b03", "b02", "vv_asc")
    series = bench.get_series_dataset("train", bands=bands)
    sample = series[0]
    assert isinstance(sample, TemporalSeries)
    rows = series.dataset._inner.data_df.read(0)
    raw_dates = [int(d) for d in rows.loc[rows["tortilla:id"] == "s2", "dates"].iloc[0]]
    assert sample.steps == len(raw_dates)
    assert sample.frames.shape[1:] == (len(bands), 128, 128)
    assert sample.year.tolist() == [d // 10000 for d in raw_dates]
    assert sample.doy.diff()[sample.year.diff() == 0].gt(0).all()
    assert sample.frame_valid.all()
    assert sample.pixel_valid is None
    assert sample.frames.isfinite().all()
    assert sample.mask.dtype == torch.long

    legacy = bench.get_dataset("train", bands=bands, time_steps=12)[0]["image"]
    even = COMPOSITORS.build("even", steps=12)(sample)
    assert even.frames.shape == legacy.shape
    # Only the S2 schedule channels match; time_steps subsamples S1 on its own dates, while the
    # series aligns S1 to the S2 dates by nearest acquisition, so vv_asc is not compared.
    assert torch.equal(even.frames[:, :3], legacy[:, :3])
