import preprocess
import numpy as np
import pandas as pd
from    pandas.testing import assert_frame_equal
import pytest
from pathlib import Path

@pytest.fixture
def raw_df(raw_csv: str) -> pd.DataFrame:
    return preprocess.load_dataset(raw_csv)

@pytest.fixture
def raw_csv(tmp_path: Path):
    f = tmp_path / "data.csv"
    f.write_text(
        "842302,M,17.99,10.38\n"
        "842517,B,20.57,17.77\n"
        "843009,M,19.69,21.25\n"
    )
    return str(f)

@pytest.fixture
def clean_df():
    return pd.DataFrame({
            1: [1, 0, 1],
            2: [17.99, 20.57, 19.69],
            3: [10.38, 17.77, 21.25]
            })

# ---------- load_dataset ----------
def test_load_dataset_shape(raw_csv: str):            # nombre de lignes et de colonnes attendu
    df = preprocess.load_dataset(raw_csv)
    assert (df.shape) == (3, 4)

def test_load_dataset_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        t = tmp_path / "t"
        preprocess.load_dataset(str(t))

def test_load_dataset_empty_file(tmp_path: Path):
    with pytest.raises(pd.errors.EmptyDataError):
        e = tmp_path / "e"
        e.write_text("")
        preprocess.load_dataset(str(e))

def test_load_dataset_permission_error(tmp_path: Path):
    with pytest.raises(PermissionError):
        p = tmp_path / "p"
        p.write_text("You're not supposed to see this")
        p.chmod(0o000)
        preprocess.load_dataset(str(p))

def test_load_dataset_binary_file(tmp_path: Path):
    f = tmp_path / "binary.csv"
    f.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    with pytest.raises(UnicodeDecodeError):
        preprocess.load_dataset(str(f))

def test_load_dataset_non_numeric_feature(tmp_path: Path):
    row = ["842302", "M"] + ["1.0"] * 30
    row[5] = "abc"
    f = tmp_path / "bad.csv"
    f.write_text(",".join(row) + "\n")
    with pytest.raises(ValueError):
        preprocess.check_numeric_features(pd.read_csv(f, header=None))

# ---------- clean ----------

def test_clean_mapping(raw_df: pd.DataFrame, clean_df: pd.DataFrame):        # la 1re ligne est une donnée, pas un en-tête
    df = preprocess.clean(raw_df)
    assert not (df.equals(raw_df))
    
    assert_frame_equal(df, clean_df)

def test_clean_empty_data():
    empty_dataset = pd.DataFrame()
    with pytest.raises(pd.errors.EmptyDataError):
        preprocess.clean(empty_dataset)

def test_clean_invalid_data():
    s = "this shouldn't work"
    with pytest.raises(TypeError):
        preprocess.clean(s)

# ---------- save ----------
def test_save_clean_dataset(tmp_path: Path, clean_df: pd.DataFrame):
    s = tmp_path / "s"
    s.touch()
    preprocess.save(clean_df, path=str(s))
    cf = pd.read_csv(str(s), header=None)
    cf.columns = cf.columns.astype(int)
    clean_df.columns = range(clean_df.shape[1])
    assert_frame_equal(clean_df, cf, check_names=False)

def test_save_invalid_dataset(tmp_path: Path):
    f = tmp_path / "f"
    f.touch()
    s = "This shouldn't work"
    with pytest.raises(TypeError):
        preprocess.save(s, str(f))

def test_save_empty_dataset(tmp_path: Path):
    f = tmp_path / "f"
    f.touch()
    empty_dataset = pd.DataFrame()
    with pytest.raises(pd.errors.EmptyDataError):
        preprocess.save(empty_dataset, str(f))

def test_save_empty_file_name(clean_df: pd.DataFrame):
    with pytest.raises(FileNotFoundError):
        preprocess.save(clean_df, "")

def test_save_no_perm_file(tmp_path: Path, clean_df: pd.DataFrame):
    with pytest.raises(PermissionError):
        p = tmp_path / "p"
        p.write_text("You're not supposed to see this")
        p.chmod(0o000)
        preprocess.save(clean_df, str(p))

# ---------- split ----------
def test_shuffle_keeps_rows(clean_df: pd.DataFrame):          # memes lignes, autre ordre possible
    out = preprocess.shuffle(clean_df, seed=0)
    assert len(out) == len(clean_df)
    assert_frame_equal(out.sort_values(list(out.columns)).reset_index(drop=True),
                       clean_df.sort_values(list(clean_df.columns)).reset_index(drop=True))


def test_shuffle_same_seed_same_order(clean_df: pd.DataFrame):
    assert_frame_equal(preprocess.shuffle(clean_df, seed=7), preprocess.shuffle(clean_df, seed=7))


def test_shuffle_does_not_modify_input(clean_df: pd.DataFrame):
    before = clean_df.copy()
    preprocess.shuffle(clean_df, seed=0)
    assert_frame_equal(clean_df, before)


def test_shuffle_invalid_data():
    with pytest.raises(TypeError):
        preprocess.shuffle([1, 2, 3], seed=0)


def test_split_no_data():
    with pytest.raises(pd.errors.EmptyDataError):
        empty = pd.DataFrame()
        preprocess.split(empty, 0.5)

def test_split_nan():
    with pytest.raises(TypeError):
        s = "not a Dataframe"
        preprocess.split(s, 0.2)

def test_split_ratio(clean_df):
    t, v = preprocess.split(clean_df, 0.5)
    sample = pd.DataFrame(clean_df[:1:])
    assert_frame_equal(sample, t)
    sample = pd.DataFrame(clean_df[1::])
    assert_frame_equal(sample, v)

def test_split_low_ratio(clean_df):
    t, v = preprocess.split(clean_df, 0.1)
    sample = pd.DataFrame(clean_df[:0:])
    assert_frame_equal(sample, t)
    sample = pd.DataFrame(clean_df[0::])
    assert_frame_equal(sample, v)

# ---------- fit_scaler ----------
@pytest.fixture
def features():
    """Features only (no label): f3 is constant."""
    return pd.DataFrame({
            2: [1.0, 2.0, 3.0],
            3: [100.0, 200.0, 300.0],
            4: [5.0, 5.0, 5.0]
            })

def test_fit_scaler_mean(features: pd.DataFrame):            # one mean per column
    mean, _ = preprocess.fit_scaler(features)
    np.testing.assert_allclose(mean, [2.0, 200.0, 5.0])

def test_fit_scaler_std(features: pd.DataFrame):             # divides by n, and constant column: 0 -> 1
    _, std = preprocess.fit_scaler(features)
    np.testing.assert_allclose(std, [np.sqrt(2 / 3), 100 * np.sqrt(2 / 3), 1.0])

def test_fit_scaler_does_not_modify_input(features: pd.DataFrame):
    original = features.copy()
    preprocess.fit_scaler(features)
    assert_frame_equal(features, original)

# ---------- transform ----------
def test_transform_values():                                 # z = (x - mean) / std
    X = pd.DataFrame({2: [10.0, 14.0], 3: [0.0, 300.0]})
    result = preprocess.transform(X, np.array([12.0, 100.0]), np.array([2.0, 50.0]))
    assert_frame_equal(result, pd.DataFrame({2: [-1.0, 1.0], 3: [-2.0, 4.0]}))

def test_transform_train_is_standardized(features: pd.DataFrame):
    mean, std = preprocess.fit_scaler(features)
    result = preprocess.transform(features, mean, std).to_numpy()
    np.testing.assert_allclose(result.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(result.std(axis=0), [1.0, 1.0, 0.0], atol=1e-12)

def test_transform_constant_column(features: pd.DataFrame):  # zeros, not nan
    mean, std = preprocess.fit_scaler(features)
    result = preprocess.transform(features, mean, std)
    assert (result[4] == 0.0).all()

def test_transform_validation_uses_train_stats(features: pd.DataFrame):
    mean, std = preprocess.fit_scaler(features)
    valid = pd.DataFrame({2: [2.0], 3: [400.0], 4: [6.0]}, index=[3])   # index continues after split
    result = preprocess.transform(valid, mean, std)
    expected = pd.DataFrame({2: [0.0], 3: [np.sqrt(6)], 4: [1.0]}, index=[3])
    assert_frame_equal(result, expected)

def test_transform_does_not_modify_input(features: pd.DataFrame):
    original = features.copy()
    mean, std = preprocess.fit_scaler(features)
    preprocess.transform(features, mean, std)
    assert_frame_equal(features, original)
