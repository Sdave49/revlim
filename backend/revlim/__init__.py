"""RevLim — CPU-only local streaming proxy and overthinking detector."""

from revlim.config import RevLimSettings, get_settings, scrub_secrets

__version__ = "0.1.0"
__all__ = ["RevLimSettings", "__version__", "get_settings", "scrub_secrets"]
