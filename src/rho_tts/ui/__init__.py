"""rho-tts Web UI and voice profile configuration."""

__all__ = ["launch_ui"]


def __getattr__(name):
    if name == "launch_ui":
        from .app import launch_ui

        return launch_ui
    raise AttributeError(name)
