"""Stage an isolated, one-use developer configuration."""

import json
import os
from pathlib import Path
import subprocess
import tempfile


def launch(sim, target, config, *, bundle):
    run = config["run"]
    name = "https-" + run + ".json"
    env = dict(PHONON_SILENT_TEST=run, PHONON_HTTPS_TEST=run)
    if sim:
        root = subprocess.check_output(
            ["xcrun", "simctl", "get_app_container", target, bundle, "data"], text=True
        ).strip()
        file = Path(root) / "tmp" / name
        with os.fdopen(
            os.open(file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
        ) as f:
            json.dump(config, f)
        try:
            subprocess.run(
                [
                    "xcrun",
                    "simctl",
                    "launch",
                    "--terminate-running-process",
                    target,
                    bundle,
                    "--listen",
                ],
                check=True,
                timeout=25,
                stdout=subprocess.DEVNULL,
                env={**os.environ, **{"SIMCTL_CHILD_" + k: v for k, v in env.items()}},
            )
        except BaseException:
            file.unlink(missing_ok=True)
            raise
        return file

    cli = ["xcrun", "devicectl", "device"]
    dest = ["--device", target, "--timeout", "35"]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / name
        path.write_text(json.dumps(config))
        subprocess.run(
            cli
            + [
                "copy",
                "to",
                *dest,
                "--domain-type",
                "appDataContainer",
                "--domain-identifier",
                bundle,
                "--source",
                str(path),
                "--destination",
                "tmp/" + name,
            ],
            check=True,
            timeout=45,
            stdout=subprocess.DEVNULL,
        )
    subprocess.run(
        cli
        + [
            "process",
            "launch",
            *dest,
            "--terminate-existing",
            "--environment-variables",
            json.dumps(env),
            bundle,
            "--",
            "--listen",
        ],
        check=True,
        timeout=45,
        stdout=subprocess.DEVNULL,
    )
    return None
