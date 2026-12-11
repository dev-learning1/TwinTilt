"""C++ 확장 모듈 twintilt_core가 설치되어 import되는지 확인한다 (`pip install -e .`)."""

import twintilt_core


def test_core_module_has_version() -> None:
    assert isinstance(twintilt_core.__version__, str)
    assert twintilt_core.__version__
