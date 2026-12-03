"""Make an isolated model directory for a simulated rack translation."""
import argparse
import json
from pathlib import Path
from shutil import copyfile


def translated_fixture(source, destination, delta_x):
    if not -.08 <= delta_x <= .08:
        raise ValueError("Study rack translation is limited to ±80 mm")
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("three-bag-bc.npz", "three-bag-clear-return.npz", "release-calibration.json",
                 "multimodal-act.npz", "multimodal-rbf.npz", "contact-head.json"):
        copyfile(source/name,destination/name)
    fixture = json.loads((source/"fixture.json").read_text())
    fixture["board_x_m"] += delta_x
    fixture["simulation_rack_translation_m"] = [delta_x,0.,0.]
    (destination/"fixture.json").write_text(json.dumps(fixture,indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--delta-x-m", type=float, required=True)
    options = cli.parse_args()
    translated_fixture(options.source,options.destination,options.delta_x_m)
