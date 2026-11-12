import json

from train import load_hyperparams


def write(path, data):
    path.write_text(json.dumps(data))
    return str(path)


def test_local_overrides_general(tmp_path):
    general = write(tmp_path / "general.json", {"lr": 2e-5, "batch_size": 32, "seed": 42})
    local = write(tmp_path / "local.json", {"batch_size": 64})
    hp = load_hyperparams(general, local)
    assert hp == {"lr": 2e-5, "batch_size": 64, "seed": 42}


def test_missing_local_file_uses_general(tmp_path):
    general = write(tmp_path / "general.json", {"lr": 2e-5})
    assert load_hyperparams(general, str(tmp_path / "does_not_exist.json")) == {"lr": 2e-5}
    assert load_hyperparams(general, None) == {"lr": 2e-5}