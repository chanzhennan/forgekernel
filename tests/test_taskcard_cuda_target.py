"""Task target -> initial CUDA stub -> original builder/export, CPU-only/no git."""
from types import SimpleNamespace
import json

import pytest

from forgekernel import taskcard, leaderboard as lb
from test_leaderboard_cuda_student import card_lb  # noqa: F401
from test_binref import base, sol_root, _no_network  # noqa: F401


def stub(language="cuda", arch="sm120"):
    task = SimpleNamespace(name="copy", language=language, arch=arch,
                           shapes=[SimpleNamespace(name="small", axes={"n": 128})])
    check = SimpleNamespace(definition={"inputs": {"x": {"shape": ["n"], "dtype": "float32"}},
                                       "outputs": {"y": {"shape": ["n"], "dtype": "float32"}}},
                            inputs=["x"])
    return taskcard.render_kernel_stub(task, check)


def install_task_problem(card):
    # The reused card fixture has an RMS destination-passing signature; give
    # export the matching task's value-returning definition, not a fake checker.
    path = card / lb.PROBLEM_FILE
    problem = json.loads(path.read_text())
    problem["definition"] = {"name": "copy", "inputs": {"x": {"shape": ["n"], "dtype": "float32"}},
                             "outputs": {"y": {"shape": ["n"], "dtype": "float32"}}}
    problem["dps"] = False
    path.write_text(json.dumps(problem))


@pytest.mark.parametrize("arch,expected", [
    ("sm120", "-arch=sm_120"),
    ("sm100", "-gencode=arch=compute_100a,code=sm_100a"),
    ("sm90", "-gencode=arch=compute_100a,code=sm_100a"),
])
def test_task_stub_builder_and_actual_export_targets(card_lb, arch, expected):
    builder, _, card, _ = card_lb
    install_task_problem(card)
    source = stub(arch=arch)
    (card / "kernel.cu").write_text(source)
    flags = builder.cuda_kernel_flags(source)
    assert flags == ["-O3", "--use_fast_math", expected]
    assert lb.cuda_kernel_flags(source) == flags
    exported = lb.export_solution(card, name="target_check", author="test")
    assert exported["spec"]["compile_options"]["cuda_cflags"] == flags
    if arch == "sm120":
        assert source.startswith("// fk-cuda-cflags: -arch=sm_120\n")
        assert "100a" not in " ".join(flags)
    else:
        assert "fk-cuda-cflags" not in source


@pytest.mark.parametrize("flag", ["-arch=sm_120a", "-gencode=arch=compute_120,code=sm_120"])
def test_replace_initial_target_preserves_explicit_flag_priority(card_lb, flag):
    builder, _, card, _ = card_lb
    install_task_problem(card)
    # Replace, never append: user edits the initial source directive.
    source = stub().replace("-arch=sm_120", flag)
    assert source.count("fk-cuda-cflags:") == 1
    flags = builder.cuda_kernel_flags(source)
    assert flags == lb.cuda_kernel_flags(source) == ["-O3", "--use_fast_math", flag]
    (card / "kernel.cu").write_text(source)
    assert lb.export_solution(card, name="explicit", author="test")["spec"]["compile_options"]["cuda_cflags"] == flags


def test_dsl_stub_is_arch_independent_and_has_no_cuda_flags():
    sm120 = stub(language="cutedsl", arch="sm120")
    assert sm120 == stub(language="cutedsl", arch="sm100")
    assert "fk-cuda-cflags" not in sm120
    assert "def run(x):" in sm120
    assert "#include" not in sm120
