"""Custom exception with file/line context."""

import sys


class FraudShieldError(Exception):
    """Wrap an error with the file and line where it originated."""

    def __init__(self, message: str) -> None:
        _, _, tb = sys.exc_info()
        if tb is not None:
            filename = tb.tb_frame.f_code.co_filename
            super().__init__(f"{message} (in {filename}, line {tb.tb_lineno})")
        else:
            super().__init__(message)
