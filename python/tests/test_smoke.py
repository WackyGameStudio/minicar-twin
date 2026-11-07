import minicar_twin
import twin_common


def test_packages_import():
    assert minicar_twin.__version__ == "0.1.0"
    assert twin_common.__version__
