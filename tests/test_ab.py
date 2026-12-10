"""tools/ab.py: the order is ABBA, every sample is printed, and a gain inside 3x the noise does not pass."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def ab(tmp_path, b_value, *extra):
    counter = tmp_path / "n"
    counter.write_text("0")
    # A alternates 1.00 and 1.02, so its noise against itself is 2%
    arm_a = f"n=$(cat {counter}); echo $((n + 1)) > {counter}; [ $((n % 2)) = 0 ] && echo 1.00 || echo 1.02"
    return subprocess.run([sys.executable, str(ROOT / "tools/ab.py"), "--arm", f"A={arm_a}", "--arm",
                           f"B=echo {b_value}", "--value", "stdout", "--repeat", "2", *extra],
                          capture_output=True, text=True)


def test_the_order_is_abba_and_every_sample_is_printed(tmp_path):
    p = ab(tmp_path, "0.5")
    arms = [line.split()[3] for line in p.stdout.splitlines() if "round" in line]
    assert arms == ["A", "B", "B", "A"] * 2, p.stdout


def test_a_gain_inside_three_times_the_noise_fails(tmp_path):
    p = ab(tmp_path, "0.96")
    assert p.returncode == 1 and "FAIL" in p.stdout, p.stdout


def test_a_large_gain_passes(tmp_path):
    p = ab(tmp_path, "0.5")
    assert p.returncode == 0 and "PASS" in p.stdout, p.stdout


def test_higher_is_better_reverses_the_sign(tmp_path):
    assert ab(tmp_path, "0.5", "--higher-is-better").returncode == 1
    assert ab(tmp_path, "2.0", "--higher-is-better").returncode == 0


def test_a_failing_arm_is_an_error_not_a_result(tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / "tools/ab.py"), "--arm", "A=true", "--arm", "B=exit 3"],
                       capture_output=True, text=True)
    assert p.returncode not in (0, 1) and "exited 3" in p.stderr, p.stdout + p.stderr
