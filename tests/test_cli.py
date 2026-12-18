import subprocess
import sys
from pathlib import Path

import pytest

from compactize.cli import build_parser, main, normalize

ROOT = Path(__file__).resolve().parents[1]
CPU = ["--device", "cpu", "--dtype", "fp32"]


def test_the_original_command_line_still_means_run():
    args = build_parser().parse_args(normalize(["some/model", "Hello", "--quantization", "8bit"]))

    assert (args.command, args.model, args.prompt, args.quantization) == (
        "run",
        "some/model",
        "Hello",
        "8bit",
    )


def test_old_dtype_names_are_still_accepted():
    args = build_parser().parse_args(["run", "m", "p", "--dtype", "bfloat16"])

    assert args.dtype == "bf16"


@pytest.mark.parametrize("flag", ["--max-new-tokens", "--context", "--batch-size"])
def test_counts_must_be_positive(flag, capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "m", "p", flag, "0"])
    assert "greater than zero" in capsys.readouterr().err


def test_run_prints_only_the_reply_on_stdout(llama_dir, capsys):
    assert main(["run", str(llama_dir), "hello", "--max-new-tokens", "8", *CPU]) == 0

    out, err = capsys.readouterr()
    assert "layers on the device" in err
    assert "layers on the device" not in out


def test_streaming_does_not_change_the_reply(llama_dir, capsys):
    base = ["run", str(llama_dir), "hello", "--max-new-tokens", "8", "--quiet", *CPU]

    main(base)
    plain = capsys.readouterr().out
    main([*base, "--stream", "always"])
    streamed = capsys.readouterr().out

    assert plain == streamed


def test_prompts_file_is_answered_as_a_batch(llama_dir, tmp_path, capsys):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("one\n\ntwo\nthree\n", encoding="utf-8")

    code = main(
        [
            "run",
            str(llama_dir),
            "--prompts-file",
            str(prompts),
            "--batch-size",
            "2",
            "--max-new-tokens",
            "4",
            "--quiet",
            *CPU,
        ]
    )

    assert code == 0
    assert capsys.readouterr().out.count("=== ") == 3


def test_estimate_compares_precisions_without_loading(llama_dir, capsys):
    assert main(["estimate", str(llama_dir), "--gpu-memory", "1GB"]) == 0

    out = capsys.readouterr().out
    assert all(word in out for word in ("full", "8-bit", "4-bit"))


def test_estimate_says_how_many_layers_stream(llama_dir, capsys):
    assert main(["estimate", str(llama_dir), "--gpu-memory", "600KB", "--context", "16"]) == 0

    assert "streamed" in capsys.readouterr().out


def test_chat_keeps_history_until_reset(llama_dir, monkeypatch, capsys):
    typed = iter(["hello", "again", "/reset", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))

    assert main(["chat", str(llama_dir), "--max-new-tokens", "4", *CPU]) == 0

    assert "history cleared" in capsys.readouterr().err


def test_errors_are_one_line_not_a_traceback(tmp_path, capsys):
    assert main(["run", str(tmp_path / "nope"), "hi", *CPU]) == 1

    assert capsys.readouterr().err.strip().splitlines()[-1].startswith("error:")


def test_the_old_script_entry_point_still_works():
    result = subprocess.run(
        [sys.executable, "compactize.py", "--help"], cwd=ROOT, capture_output=True, text=True
    )

    assert result.returncode == 0
    assert "estimate" in result.stdout


def test_estimate_warns_when_streaming_needs_more_ram_than_there_is(llama_dir, monkeypatch, capsys):
    monkeypatch.setattr("compactize.system.available_ram", lambda: 1000)

    main(["estimate", str(llama_dir), "--gpu-memory", "600KB", "--context", "16"])

    assert "not enough RAM" in capsys.readouterr().out


def test_piped_output_has_no_progress_bars(llama_dir, capsys):
    main(["run", str(llama_dir), "hi", "--max-new-tokens", "4", "--stream", "never", *CPU])

    assert "Loading weights" not in capsys.readouterr().err


def test_draft_on_a_model_that_is_not_streamed_gets_a_warning(llama_dir, capsys):
    main(["run", str(llama_dir), "hi", "--max-new-tokens", "4", "--draft", str(llama_dir), *CPU])

    assert "--draft only speeds up streamed models" in capsys.readouterr().err


def test_chat_survives_a_message_that_is_too_long(llama_dir, monkeypatch, capsys):
    typed = iter(["x" * 400, "hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))

    assert main(["chat", str(llama_dir), "--max-new-tokens", "4", *CPU]) == 0

    err = capsys.readouterr().err
    assert "--context" in err
    assert "tok/s" in err  # the next message was answered


def test_replay_can_be_switched_off():
    from compactize.cli import _generation_options

    parser = build_parser()

    assert _generation_options(parser.parse_args(["run", "m", "p"])).replay
    assert not _generation_options(parser.parse_args(["run", "m", "p", "--no-replay"])).replay


def test_expert_options_reach_the_loader():
    from compactize.cli import _load_options

    args = build_parser().parse_args(
        ["run", "m", "p", "--expert-cache", "3", "--target-speed", "25", "--bandwidth", "20"]
    )

    options = _load_options(args, 128)

    assert (options.expert_slots, options.target_speed, options.bandwidth) == (3, 25.0, 20.0)


def test_estimate_says_how_experts_would_be_kept(mixtral_dir, capsys):
    base = ["estimate", str(mixtral_dir), "--context", "16", "--bandwidth", "20"]

    assert main([*base, "--gpu-memory", "500KB", "--expert-cache", "1"]) == 0

    out = capsys.readouterr().out
    assert "experts of" in out and "in RAM" in out
    assert "tok/s" in out


def test_a_run_reports_how_often_the_expert_cache_helped(mixtral_dir, capsys):
    code = main(
        ["run", str(mixtral_dir), "hello", "--max-new-tokens", "8", *CPU]
        + ["--stream", "always", "--expert-cache", "2"]
    )

    assert code == 0
    assert "expert cache" in capsys.readouterr().err
