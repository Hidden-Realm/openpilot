"""Driving health requirements for manager-owned services."""

# Projection and local phone access are optional even when requested.
# Their lifecycles remain visible in managerState and their own status.
# A dead Jetlink owner sends the drive back to the small model.
# Neither do music, maps to look at, and pages and links for a phone take part in driving: one of them being
# restarted must not keep openpilot from engaging.
ANCILLARY_PROCESSES = frozenset({'starportd', 'galaxy_hotspot', 'jetlinkd', 'netwatchd', 'drive_server', 'pine_rear', 'spotifyd', 'navtilesd',
                                 'galaxy', 'galaxy_phone', 'companion_uplink', 'usage_stats'})


def driving_process_failures(processes) -> set[str]:
  return {process.name for process in processes
          if process.shouldBeRunning and not process.running and process.name not in ANCILLARY_PROCESSES}
