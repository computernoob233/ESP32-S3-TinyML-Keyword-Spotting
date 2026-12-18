"""Fetch the original Mini Speech Commands archive or use a local cached copy."""

import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / "data"
INFO = {
    "source": "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip",
    "sha256": "49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0",
    "wav_count": 8000
}
WORDS = {"yes", "no", "go", "stop", "up", "down", "left", "right"}


def check_archive(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    if sha.hexdigest() != INFO["sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Check the original dataset archive before retrying."
        )


def main():
    DATA.mkdir(exist_ok=True)
    archive = DATA / "mini_speech_commands.zip"
    if not archive.is_file():
        tmp = archive.with_suffix(".part")
        print("Downloading Mini Speech Commands (182 MB)...", flush=True)
        with urlopen(INFO["source"], timeout=90) as response, tmp.open("wb") as out:
            copyfileobj(response, out)
        check_archive(tmp)
        tmp.replace(archive)
    else:
        print("Checking the cached archive...")
        check_archive(archive)
    with ZipFile(archive) as z:
        entries = []
        for item in z.infolist():
            parts = item.filename.split("/")
            if (
                len(parts) == 3
                and parts[0] == "mini_speech_commands"
                and parts[1] in WORDS
                and parts[2].endswith(".wav")
                and "\\" not in parts[2]
                and ":" not in parts[2]
            ):
                entries.append(item)
        if len(entries) != INFO["wav_count"]:
            raise ValueError("Unexpected number of WAV files")
        for item in entries:
            target = (DATA / item.filename).resolve()
            if not target.is_relative_to(DATA.resolve()):
                raise ValueError("Invalid destination")
            target.parent.mkdir(exist_ok=True, parents=True)
            if target.exists():
                if target.read_bytes() != z.read(item):
                    raise FileExistsError(f"Refusing to replace a different recording: {target}")
                continue
            with z.open(item) as src, target.open("xb") as out:
                copyfileobj(src, out)
    print(f"Verified archive. {len(entries)} clips in data/mini_speech_commands/")


if __name__ == "__main__":
    main()
