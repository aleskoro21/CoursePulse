import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    artifact_dir: Path
    demo_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=Path(os.getenv("COURSEPULSE_DATA_DIR", "data/raw")),
            artifact_dir=Path(os.getenv("COURSEPULSE_ARTIFACT_DIR", "artifacts")),
            demo_dir=Path(os.getenv("COURSEPULSE_DEMO_DIR", "data/demo")),
        )
