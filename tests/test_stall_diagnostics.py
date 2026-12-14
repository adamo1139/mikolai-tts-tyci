import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest

from tiny_voca import train


def test_stall_dumps_cover_worker_cleanup_and_use_the_correct_rank(tmp_path):
    with patch.object(train.faulthandler, "dump_traceback_later") as arm, \
            patch.object(train.faulthandler, "cancel_dump_traceback_later") as cancel, \
            patch.object(train.time, "monotonic", side_effect=[100, 101, 116]):
        with ExitStack() as resources:
            watch = train.StallDiagnostics(resources, tmp_path, 5, 120)
            watch.progress()
            watch.progress(548900)
            arm.assert_called_once_with(120, repeat=True, file=watch.log)
            watch.progress(548901)
            assert arm.call_count == 2
            resources.callback(cancel.assert_not_called)
        cancel.assert_called_once_with()
        assert watch.log.closed
    log = (tmp_path / "stall-rank-5.log").read_text()
    assert "rank=5" in log and "preparing_loader" in log
    assert "next_step=548901" in log and "next_step=548902" in log


def test_original_exception_is_visible_before_cleanup(monkeypatch, capsys):
    def fail(args, world, rank, resources):
        def cleanup():
            assert "RuntimeError: worker stopped" in capsys.readouterr().err
        resources.callback(cleanup)
        raise RuntimeError("worker stopped")

    monkeypatch.setattr(train, "train_run", fail)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(sys, "argv", ["train", "--train", "t", "--validation", "v",
                                     "--output", "out", "--device", "cpu", "--stall-dump-seconds", "120"])
    with pytest.raises(RuntimeError, match="worker stopped"):
        train.main()
