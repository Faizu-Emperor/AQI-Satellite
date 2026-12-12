from aqi.app.assets import load_manifest, load_sample_patch, samples_dataframe


def test_demo_manifest_loads():
    manifest = load_manifest()
    df = samples_dataframe(manifest)
    assert len(df) >= 1
    sample = df.iloc[0].to_dict()
    patch = load_sample_patch(sample)
    assert patch.ndim == 3