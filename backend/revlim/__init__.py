"""RevLim — CPU-only local streaming proxy and overthinking detector."""

from revlim.config import RevLimSettings, get_settings, scrub_secrets
from revlim.runtime import EmbeddedProxy, attach, build_child_env

__version__ = "0.2.0"
__all__ = [
    "EmbeddedProxy",
    "RevLimSettings",
    "__version__",
    "attach",
    "build_child_env",
    "get_settings",
    "scrub_secrets",
]
