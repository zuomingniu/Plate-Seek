"""Audit private plate ground truth for possible zero/letter-O transcription errors.

The source files are read-only. The generated report never contains a complete
plate string; it records only vehicle IDs, character classes, ambiguous
positions, and suggested O/0 corrections.
"""

from __future__ import annotations

import argparse
import csv
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


CA_SOURCE = "https://www.dmv.ca.gov/portal/file/25vin12-pdf/"
TX_SOURCE = "https://prod-origin.txdmv.gov/sites/default/files/body-files/License_Plate_Specifications.pdf"
KS_SOURCE = "https://www.ksrevenue.gov/dovpersplate.html"
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOC_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"


def column_index(reference: str) -> int:
    match = re.match(r"[A-Z]+", reference)
    if match is None:
        raise ValueError(f"Invalid cell reference: {reference}")
    result = 0
    for letter in match.group(0):
        result = result * 26 + ord(letter) - 64
    return result - 1


def shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    return ["".join(node.text or "" for node in item.iter(f"{{{MAIN}}}t")) for item in root]


def workbook_sheets(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    rels_root = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    rels = {node.attrib["Id"]: node.attrib["Target"] for node in rels_root.findall(f"{{{PKG_REL}}}Relationship")}
    result: list[tuple[str, str]] = []
    sheets = workbook.find(f"{{{MAIN}}}sheets")
    if sheets is None:
        return result
    for sheet in sheets:
        relation_id = sheet.attrib[f"{{{DOC_REL}}}id"]
        target = rels[relation_id].replace("\\", "/")
        if target.startswith("/"):
            sheet_path = target.lstrip("/")
        elif target.startswith("xl/"):
            sheet_path = target
        else:
            sheet_path = "xl/" + target.lstrip("/")
        result.append((sheet.attrib["name"], sheet_path))
    return result


def sheet_rows(archive: zipfile.ZipFile, path: str, strings: list[str]) -> list[list[str]]:
    root = ET.fromstring(archive.read(path))
    result: list[list[str]] = []
    for row in root.findall(f".//{{{MAIN}}}sheetData/{{{MAIN}}}row"):
        values: dict[int, str] = {}
        for cell in row.findall(f"{{{MAIN}}}c"):
            index = column_index(cell.attrib["r"])
            kind = cell.attrib.get("t", "")
            value_node = cell.find(f"{{{MAIN}}}v")
            if kind == "inlineStr":
                inline = cell.find(f"{{{MAIN}}}is")
                value = "".join(node.text or "" for node in inline.iter(f"{{{MAIN}}}t")) if inline is not None else ""
            elif value_node is None:
                value = ""
            elif kind == "s":
                value = strings[int(value_node.text)]
            else:
                value = value_node.text or ""
            values[index] = value
        width = max(values, default=-1) + 1
        result.append([values.get(index, "") for index in range(width)])
    return result


def read_plate_metadata(workbook: Path) -> dict[str, dict[str, str]]:
    with zipfile.ZipFile(workbook) as archive:
        strings = shared_strings(archive)
        for sheet_name, sheet_path in workbook_sheets(archive):
            if sheet_name != "02Plates":
                continue
            rows = sheet_rows(archive, sheet_path, strings)
            if not rows:
                return {}
            header = [value.strip() for value in rows[0]]
            indices = {name: index for index, name in enumerate(header)}
            result: dict[str, dict[str, str]] = {}
            for row in rows[1:]:
                def value(name: str) -> str:
                    index = indices.get(name)
                    return row[index].strip() if index is not None and len(row) > index else ""

                vehicle_id = value("vehicle_id").upper()
                if vehicle_id:
                    result[vehicle_id] = {
                        "plate_region": value("plate_region").upper(),
                        "plate_style": value("plate_style"),
                        "plate_id": value("plate_id"),
                    }
            return result
    raise RuntimeError("Worksheet '02Plates' was not found")


def normalize_plate(value: str) -> str:
    return "".join(character for character in value.upper() if character.isalnum())


def class_pattern(value: str) -> str:
    return "".join("A" if character.isalpha() else "N" for character in value)


def minimum_o0_correction(value: str, allowed_patterns: tuple[str, ...]) -> tuple[list[tuple[int, str, str]], str] | None:
    """Return the unique minimum O/0-only correction, if one exists."""
    candidates: list[tuple[list[tuple[int, str, str]], str]] = []
    for pattern in allowed_patterns:
        if len(value) != len(pattern):
            continue
        corrections: list[tuple[int, str, str]] = []
        valid = True
        for index, (character, expected) in enumerate(zip(value, pattern), start=1):
            actual = "A" if character.isalpha() else "N"
            if actual == expected:
                continue
            if character == "0" and expected == "A":
                corrections.append((index, "0", "O"))
            elif character == "O" and expected == "N":
                corrections.append((index, "O", "0"))
            else:
                valid = False
                break
        if valid and corrections:
            candidates.append((corrections, pattern))
    if not candidates:
        return None
    minimum = min(len(corrections) for corrections, _ in candidates)
    best = [(corrections, pattern) for corrections, pattern in candidates if len(corrections) == minimum]
    return best[0] if len(best) == 1 else None


def audit_row(vehicle_id: str, plate: str, metadata: dict[str, str]) -> dict[str, str]:
    state = metadata.get("plate_region", "")
    style = metadata.get("plate_style", "")
    pattern = class_pattern(plate)
    ambiguous = [(index, character) for index, character in enumerate(plate, start=1) if character in {"O", "0"}]
    positions = "; ".join(f"{index}:{character}" for index, character in ambiguous)

    status = "not_applicable_no_0_or_O"
    correction = ""
    rule = ""
    reason = "No letter O or digit 0 occurs in the ground-truth string."
    source = ""

    if not state:
        status = "metadata_missing" if ambiguous else "metadata_missing_no_0_or_O"
        reason = "Plate region/state is blank, so no jurisdiction-specific positional rule can be applied."
    elif state == "CA":
        allowed = ("NAAANNN", "NNNAAAN")
        rule = "California ordinary passenger sequences: NAAANNN; newer reversed sequence NNNAAAN."
        source = CA_SOURCE
        if not ambiguous:
            status = "not_applicable_no_0_or_O"
        elif pattern in allowed:
            status = "pass_positional_rule"
            reason = "Every O/0 character is already in the expected letter/number class for a California ordinary sequence."
        else:
            candidate = minimum_o0_correction(plate, allowed)
            if candidate:
                changes, matched_pattern = candidate
                status = "probable_transcription_error"
                correction = "; ".join(f"position {index}: {old} -> {new}" for index, old, new in changes)
                reason = f"Only the listed O/0 substitution(s) are needed to match {matched_pattern}. Confirm visually before editing ground truth."
            else:
                status = "manual_review_nonstandard_pattern"
                reason = "The string does not match an ordinary California sequence through a unique O/0-only correction; it may be special/personalized."
    elif state == "TX":
        allowed = ("AANANNN", "AAANNNN", "NNNAAAA")
        rule = "Texas ordinary passenger/truck series seen in official specifications: AANANNN, AAANNNN, or NNNAAAA."
        source = TX_SOURCE
        if not ambiguous:
            status = "not_applicable_no_0_or_O"
        elif pattern in allowed:
            status = "pass_positional_rule"
            reason = "Every O/0 character is already in the expected letter/number class for an official Texas series."
        else:
            candidate = minimum_o0_correction(plate, allowed)
            if candidate:
                changes, matched_pattern = candidate
                status = "probable_transcription_error"
                correction = "; ".join(f"position {index}: {old} -> {new}" for index, old, new in changes)
                reason = f"Only the listed O/0 substitution(s) are needed to match {matched_pattern}. Confirm visually before editing ground truth."
            else:
                status = "manual_review_nonstandard_pattern"
                reason = "The string does not match a listed Texas ordinary sequence through a unique O/0-only correction."
    elif state == "KS" and ambiguous:
        status = "manual_review_possible_personalized"
        rule = "Kansas personalized auto plates may contain up to 7 characters; 5-letter combinations are possible."
        source = KS_SOURCE
        reason = "A five-letter Kansas string can be valid as personalized/special, so O cannot be changed to 0 from position rules alone. Review the image."
    elif ambiguous:
        status = "manual_review_no_safe_positional_rule"
        reason = "O/0 is present, but no sufficiently specific ordinary-plate rule was applied for this state or plate type."

    return {
        "vehicle_id": vehicle_id,
        "plate_id": metadata.get("plate_id", ""),
        "plate_region": state,
        "plate_style": style,
        "plate_length": str(len(plate)),
        "class_pattern": pattern,
        "ambiguous_positions_current": positions,
        "audit_status": status,
        "probable_correction": correction,
        "applicable_rule": rule,
        "reason": reason,
        "official_source": source,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--metadata-workbook", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    metadata = read_plate_metadata(args.metadata_workbook)
    with args.ground_truth.open("r", encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    if not source_rows:
        raise RuntimeError("Ground-truth CSV is empty")

    fieldnames = source_rows[0].keys()
    vehicle_key = "vehicle_id" if "vehicle_id" in fieldnames else "vihicle_id"
    results: list[dict[str, str]] = []
    for source_row in source_rows:
        vehicle_id = (source_row.get(vehicle_key) or "").strip().upper()
        plate = normalize_plate(source_row.get("plate_text") or "")
        if not vehicle_id or not plate:
            continue
        results.append(audit_row(vehicle_id, plate, metadata.get(vehicle_id, {})))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_fields = [
        "vehicle_id", "plate_id", "plate_region", "plate_style", "plate_length",
        "class_pattern", "ambiguous_positions_current", "audit_status",
        "probable_correction", "applicable_rule", "reason", "official_source",
    ]
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(results)

    counts: dict[str, int] = {}
    for row in results:
        counts[row["audit_status"]] = counts.get(row["audit_status"], 0) + 1
    print(f"Audited ground-truth rows: {len(results)}")
    for status in sorted(counts):
        print(f"  {status}: {counts[status]}")
    print("Probable transcription errors:")
    probable = [row for row in results if row["audit_status"] == "probable_transcription_error"]
    if probable:
        for row in probable:
            print(f"  {row['vehicle_id']}: {row['probable_correction']}")
    else:
        print("  none")
    print(f"Privacy-safe report: {args.output}")


if __name__ == "__main__":
    main()
