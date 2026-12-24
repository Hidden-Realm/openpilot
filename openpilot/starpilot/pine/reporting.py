"""StarPilot sends crash reports, a drive's small log with them, and usage statistics to its own developers.

They cannot help with a fork, and people who installed a fork did not choose to report to them. So those reports leave the
comma only when it runs StarPilot itself.
"""

from __future__ import annotations


def allowed() -> bool:
  try:
    from openpilot.common.version import get_build_metadata
    from openpilot.starpilot.software.update_sources import official_origin
    return official_origin(get_build_metadata().openpilot.git_origin) is not None
  except Exception:
    return False  # when in doubt, nothing leaves
