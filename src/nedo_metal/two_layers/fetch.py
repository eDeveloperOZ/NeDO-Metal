"""Fetch only the two NPZ members needed from the authors' public example archive."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import errno
import subprocess
from tempfile import TemporaryDirectory

from .scene import verify_files

URL = (
    "https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk"
    "?rlkey=v2drpf47bvf4g9t86a9f67jxh&dl=1"
)


def fetch(destination):
    destination = Path(destination)
    if destination.exists():
        verify_files(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp, ExitStack() as stack:
        # macOS ships curl and libarchive tar. -q stops after the requested members.
        download = stack.enter_context(
            subprocess.Popen(
                ["/usr/bin/curl", "-fLsS", "--connect-timeout", "30", URL],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        )
        unwrap = stack.enter_context(
            subprocess.Popen(
                ["/usr/bin/tar", "-xOqf", "-", "nedo-examples.zip"],
                stdin=download.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        )
        download.stdout.close()
        try:
            subprocess.run(
                [
                    "/usr/bin/tar",
                    "-xqf",
                    "-",
                    "-C",
                    temp,
                    "nedo-examples/two-layers/garment.npz",
                    "nedo-examples/two-layers/body.npz",
                ],
                stdin=unwrap.stdout,
                check=True,
            )
        finally:
            unwrap.stdout.close()
            for process in (unwrap, download):
                if process.poll() is None:
                    process.terminate()
        data = Path(temp) / "nedo-examples" / "two-layers"
        verify_files(data)
        try:
            data.rename(destination)
        except OSError as error:
            # A concurrent fetch may have published its verified copy first.
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            verify_files(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("outputs/nedo-examples/two-layers")
    )
    fetch(parser.parse_args().data)
