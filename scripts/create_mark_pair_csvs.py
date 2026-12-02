"""
Script that reads all marks from a database folder on a disk.

It creates two selections:
- a full set that can be used to fit an LR system.
- a smaller sample set for testing purposes. It is a subset of the full set.
"""

from datetime import date
from pathlib import Path
import os
import random
import pandas as pd

import confidence

# Parameter and output settings.
current_date = date.today()
database_file = f"{current_date}_database.csv"
h0_pairs_file = f"{current_date}_h0_pairs.csv"
h1_pairs_file = f"{current_date}_h1_pairs.csv"
N_PER_WEAPON_TYPE = 1000

# A sample will be generated; this can serve as a test set to investigate if a new scorer
# (significantly) changes the resulting LR system.
sample_file = f"{current_date}_sample.csv"
N_SAMPLE_PER_HYP_PER_TYPE = 9
samples = []  # Collect the mark pairs for the sample in a list, so we can put H0 and H1 pairs in the same file.

# Read disk_path from 'local.yaml'
base_path = Path(os.path.dirname(os.path.abspath(__file__)))
config = confidence.loadf(base_path / "local.yaml")
disk_path = config.data_from_disk_path


def has_tool_entry(path, tool_entry):
    """Return true if a subfolder of the path has the name tool_entry."""
    for root, dirs, files in os.walk(path):
        if tool_entry in "".join(dirs):
            return True
    return False


def get_material(casing_path):
    """Get the material of a given casing."""
    mat = "Unknown"
    for line in open(Path(casing_path) / "db.scratch"):
        if "MATERIAL" in line:
            mat = line.split("=")[1].strip()
            break
    return mat


def parse_entry(casing_path):
    local_casing_path = casing_path.replace(disk_path, "")

    # There should be 4 parts: /DATABASE_NAME/tool-entries/ID/SAMPLE
    # Check that there are 4 slashes in the string
    if local_casing_path.count(os.sep) != 4:
        return None

    if local_casing_path.split(os.sep)[2] != "tool-entries":
        return None

    database = local_casing_path.split(os.sep)[1]
    weapon_id = local_casing_path.split(os.sep)[3]
    mark_id = local_casing_path.split(os.sep)[4]

    has_breech_face = has_tool_entry(casing_path, "breech_face")
    has_firing_pin = has_tool_entry(casing_path, "firing_pin")

    # Each mark should have either breech_face or firing_pin.
    if not (has_breech_face or has_firing_pin):
        return None

    mat = get_material(casing_path)

    return (database, weapon_id, mark_id, mat, local_casing_path)


# Read all bullet casing folders, and save them in a csv file called `database_file`.
# Only do this if the `database_file` does not exist.
if not Path(database_file).exists():
    with open(database_file, "a") as f:
        for database in os.walk(Path(disk_path)):
            if e := parse_entry(database[0]):
                f.write(",".join(e) + "\n")
db = pd.read_csv(database_file, names=["database", "weapon_id", "mark_id", "material", "path"])


def choose_index_given_materials(materials):
    """Choose an index for materials.

    First, create a set of all possible material combinations. Then, pick one at random.
    Return a pair that has this material combination.
    """
    options = set()
    for i, sm1 in enumerate(materials):
        for j, sm2 in enumerate(materials):
            if i == j:
                continue
            options.add((sm1, sm2))

    if len(options) == 1:
        return (0, 1)

    random_option = random.choice(list(options))
    index1 = materials.index(random_option[0])
    if random_option[0] == random_option[1]:
        index2 = materials.index(random_option[1], index1 + 1)
    else:
        index2 = materials.index(random_option[1])

    return (index1, index2)


# Keep track of marks added, to select the same marks when making different source pairs.
all_marks = []
with open(h1_pairs_file, "a") as f:
    f.write("Weapon1,Weapon2,Material1,Material2,hypothesis\n")
    for database in db["database"].unique():
        added_to_sample = 0

        db_subset = db[db["database"] == database]
        for weapon_id in db_subset["weapon_id"].unique():
            marks = db_subset[db_subset["weapon_id"] == weapon_id]

            # We need at least two marks to create a pair.
            if len(marks) <= 1:
                continue

            mark_ids = marks["mark_id"].tolist()
            materials = marks["material"].tolist()

            i1, i2 = choose_index_given_materials(materials)
            m1 = marks.iloc[i1]
            m2 = marks.iloc[i2]

            all_marks.append(random.choice([m1, m2]))
            f.write(f"{m1['path']},{m2['path']},{materials[i1]},{materials[i2]},1\n")

            if added_to_sample < N_SAMPLE_PER_HYP_PER_TYPE:
                samples.append(f"{m1['path']},{m2['path']},{materials[i1]},{materials[i2]},1\n")
                added_to_sample += 1


with open(h0_pairs_file, "a") as f:
    f.write("Weapon1,Weapon2,Material1,Material2,hypothesis\n")

    total_h0_count = 0

    for database in db["database"].unique():
        # Keep track of the comparisons, so we can pick a sample at the end.
        compared_casings = []

        db_marks_to_compare = list()

        db_subset = db[db["database"] == database]
        weapon_ids = db_subset["weapon_id"].unique()
        if len(weapon_ids) < N_PER_WEAPON_TYPE:
            sampled_weapon_ids = weapon_ids
        else:
            sampled_weapon_ids = random.sample(list(weapon_ids), N_PER_WEAPON_TYPE)

        print(f"Database: {database}, Sampled weapon_ids: {len(sampled_weapon_ids)} / {len(weapon_ids)}")
        for weapon_id in sampled_weapon_ids:
            # Find in all_marks the mark with the same weapon_id.
            mark = next((m for m in all_marks if m["weapon_id"] == weapon_id), None)
            if mark is not None:
                db_marks_to_compare.append(mark)

        for i, mark1 in enumerate(db_marks_to_compare):
            for j, mark2 in enumerate(db_marks_to_compare):
                if i >= j:
                    continue

                comp_str = f"{mark1['path']},{mark2['path']},{mark1['material']},{mark2['material']},0\n"
                compared_casings.append(comp_str)
                f.write(comp_str)

        samples += random.sample(compared_casings, N_SAMPLE_PER_HYP_PER_TYPE)

with open(sample_file, "a") as f:
    f.write("Weapon1,Weapon2,Material1,Material2,hypothesis\n")

    for s in samples:
        f.write(s)
