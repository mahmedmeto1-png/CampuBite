"""Rebuild everything for Phase 1: data -> CSV -> database -> docs -> validation."""
from src.data_generation.generate_data import generate_all, write_raw_files
from src.database.build_db import create_database
from src.database import documentation as doc
from src.database.validate_db import run_validation

if __name__ == "__main__":
    print("1/4 generating synthetic data (seed 42) ...")
    write_raw_files(generate_all())
    print("2/4 building SQLite database ...")
    print(create_database())
    print("3/4 generating ER diagram + data dictionary ...")
    doc.draw_er_diagram(); doc.write_mermaid(); doc.write_data_dictionary()
    print("4/4 validating ...")
    r = run_validation()
    print(f"{r['passed']}/{r['total']} validation checks passed")
