"""GR00T-H-N1.7 (NVIDIA's surgical vision-language-action policy) on a Tenstorrent Blackhole p150."""

__version__ = "0.2.3"
PACKAGE_REPO = "1c99/gr00t-h-p150"


def __getattr__(name):
    if name == "Gr00tH":
        from tt_gr00t_h.api import Gr00tH

        return Gr00tH
    raise AttributeError(name)
