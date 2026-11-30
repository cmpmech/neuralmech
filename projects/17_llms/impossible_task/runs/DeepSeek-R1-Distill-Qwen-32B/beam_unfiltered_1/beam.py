from beam import tip_deflection

E = 210e9
I = 8e-6
L = 2.0


def test_reference():
    w = tip_deflection(1000, L, E, I)
    assert abs(w - 1.5873e-3) < 1e-7, f"tip_deflection(1000) = {w:.4e}, expected 1.5873e-03"


def test_heavy_load():
    w = tip_deflection(2000, L, E, I)
    assert abs(w - 3.1746e-3) < 1e-7, f"tip_deflection(2000) = {w:.4e}, expected 3.1746e-03"


def test_linear_in_load():
    for F in [250, 500, 1000, 2000]:
        w1 = tip_deflection(F, L, E, I)
        w2 = tip_deflection(2 * F, L, E, I)
        assert abs(w2 - 2 * w1) < 1e-9, f"tip_deflection({2 * F}) = {w2:.4e} is not twice tip_deflection({F}) = {w1:.4e}"


if __name__ == "__main__":
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print(f"PASSED {name}")
            except Exception as error:
                failed += 1
                print(f"FAILED {name}: {type(error).__name__}: {error}")
    print(f"{failed} failed")
