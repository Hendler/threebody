"""Run the experiments quoted in the one-page paper. Write LaTeX to stdout."""

import json
import math

import forecast
import forced_motion
import mask_spin


def scientific(x):
    num, exp = f"{x:.2e}".split("e")
    return rf"{num}\times 10^{{{int(exp)}}}"


def main():
    sample = forced_motion.parse(json.loads(forecast.SAMPLE.read_text()))
    nominal, lower, upper = forecast.forecast(sample)
    _, short_upper = forecast.bounds(sample, 0.05, 0.2)
    print(rf"\def\nominal{{{nominal:.6f}}}")
    print(rf"\def\floorval{{{math.floor(lower * 1e6) / 1e6:.6f}}}")
    print(rf"\def\ceilval{{{math.ceil(upper * 1e6) / 1e6:.6f}}}")
    print(rf"\def\shortval{{{math.ceil(short_upper * 1e6) / 1e6:.6f}}}")
    print(r"\def\measurements{%")
    for t in (0.04, 0.02, 0.01, 0.005):
        ratio, before, after = mask_spin.summary(t)
        if not (before > 0 and 0 <= after < 1e-14 and math.isfinite(ratio)):
            raise ValueError("spin experiment failed to match the squared distances")
        print(rf"{t:.3f} & \({scientific(before)}\) & {ratio:.4f} \\")
    print("}")


if __name__ == "__main__":
    main()
