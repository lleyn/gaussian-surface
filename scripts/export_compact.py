"""Сборка комплекта заголовков для ветки compact без копирования численного кода вручную."""
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, help="Каталог отдельной рабочей копии ветки compact")
args = parser.parse_args()
source = Path(__file__).resolve().parents[1] / "include"
destination = args.directory.resolve() / "include"
if destination == source:
    parser.error("Нужен отдельный каталог для экспорта")
headers = source / "gaussian_surface"
core = (headers / "grfs_core.h").read_text(encoding="utf-8").splitlines()
for filename in ("neighbor_search.h", "gaussian_surface/neighbor_search.h",
                 "gaussian_surface/sgs_compact.h", "gaussian_surface/surface_statistics.h",
                 "gaussian_surface/grfs_compact.h"):
    data = (source / filename).read_bytes()
    if filename.endswith("grfs_compact.h"):
        include = b'#include "grfs_core.h"'
        if data.count(include) != 1 or core[0] != "#pragma once":
            raise ValueError("Изменился формат заголовков GRFS")
        data = data.replace(include, "\n".join(core[2:]).encode("utf-8"))
    path = destination / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
