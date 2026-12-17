"""`forge serve` picks the C++/CUDA path on a GPU and the Python reference path on the CPU, unless told otherwise."""

from forge.cli import engine_config, parser, resolve_backends


def test_gpu_defaults_to_the_fast_path():
    assert resolve_backends("cuda", None, None, None) == ("cpp", "cpp", "cuda")


def test_cpu_defaults_to_the_reference_path():
    assert resolve_backends("cpu", None, None, None) == ("python", "python", "reference")


def test_explicit_choices_win_and_stay_consistent():
    assert resolve_backends("cuda", "python", None, None) == ("python", "python", "cuda")  # cpp scheduler needs cpp KV
    assert resolve_backends("cuda", None, None, "reference") == ("cpp", "cpp", "reference")
    assert resolve_backends("cpu", "cpp", "cpp", None) == ("cpp", "cpp", "reference")


def test_engine_config_from_the_command_line():
    def picked(argv):
        c = engine_config(parser().parse_args(["serve", *argv]))
        return c.device, c.kv_backend, c.scheduler_backend, c.kernels

    assert picked(["--model", "tiny"]) == ("cpu", "python", "python", "reference")
    assert picked([]) == ("cuda", "cpp", "cpp", "cuda")
