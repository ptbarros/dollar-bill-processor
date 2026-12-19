"""Backups leave secrets out unless asked: AI keys and the Send to Paul group code."""
import zipfile

import yaml

from dollar_detective.backup_manager import create_backup


def _settings(tmp_path):
    dd = tmp_path / "data"
    dd.mkdir()
    (dd / "user_settings.yaml").write_text(yaml.safe_dump({
        "ai": {"anthropic_api_key": "sk-ant-SECRET", "provider": "anthropic"},
        "ui": {"report_group_code": "GREENBACK42", "theme": "dark"},
    }))
    return dd


def _restored_settings(zp):
    return yaml.safe_load(zipfile.ZipFile(zp).read("data/user_settings.yaml"))


def test_backup_without_keys_blanks_secrets(tmp_path):
    dd = _settings(tmp_path)
    zp = tmp_path / "b.zip"
    create_backup(zp, ["settings"], include_api_keys=False, data_dir=dd)
    s = _restored_settings(zp)
    assert s["ai"]["anthropic_api_key"] == "" and s["ai"]["provider"] == "anthropic"
    assert s["ui"]["report_group_code"] == "" and s["ui"]["theme"] == "dark"


def test_backup_with_keys_keeps_them(tmp_path):
    dd = _settings(tmp_path)
    zp = tmp_path / "b.zip"
    create_backup(zp, ["settings"], include_api_keys=True, data_dir=dd)
    s = _restored_settings(zp)
    assert s["ai"]["anthropic_api_key"] == "sk-ant-SECRET"
    assert s["ui"]["report_group_code"] == "GREENBACK42"


def test_backup_default_leaves_keys_out(tmp_path):
    # A caller that doesn't say (the CLI, a script) must not get secrets.
    dd = _settings(tmp_path)
    zp = tmp_path / "b.zip"
    create_backup(zp, ["settings"], data_dir=dd)
    s = _restored_settings(zp)
    assert s["ai"]["anthropic_api_key"] == ""
    assert s["ui"]["report_group_code"] == ""
