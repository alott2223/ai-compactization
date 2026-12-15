import json

from compactize.cli import main


def test_bench_reports_one_row_per_mode(llama_dir, capsys):
    code = main(
        [
            "bench",
            str(llama_dir),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--quantization",
            "none",
            "--max-new-tokens",
            "6",
            "--json",
        ]
    )

    (row,) = json.loads(capsys.readouterr().out)
    assert code == 0
    assert row["quantization"] == "none"
    assert row["new_tokens"] == 6
    assert row["tokens_per_second"] > 0
    assert row["streamed_layers"] == 0


def test_bench_keeps_going_when_a_mode_fails(llama_dir, capsys):
    code = main(
        [
            "bench",
            str(llama_dir),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--quantization",
            "none",
            "--stream",
            "never",
            "--max-gpu-memory",
            "50KB",
            "--json",
        ]
    )

    (row,) = json.loads(capsys.readouterr().out)
    assert code == 1
    assert "does not fit" in row["error"]


def test_doctor_reports_the_libraries_it_found(capsys):
    assert main(["doctor"]) in (0, 1)

    out = capsys.readouterr().out
    assert all(word in out for word in ("torch", "transformers", "bitsandbytes", "RAM"))
