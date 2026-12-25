import re


INDIAN_REGION_CODES = set("""
AN AP AR AS BR CG CH DD DL DN GA GJ
HP HR JH JK KA KL LA LD MH ML MN MP
MZ NL OD OR PB PY RJ SK TN TR TS TG
UK UA UP WB
""".split())


def clean_plate_text(text):

    return re.sub(
        r"[^A-Z0-9]",
        "",
        str(text).upper()
    )


def validate_plate_format(text):

    text = clean_plate_text(text)

    bh_pattern = (
        r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$"
    )

    standard_pattern = (
        r"^[A-Z]{2}[0-9]{1,2}"
        r"[A-Z]{0,3}[0-9]{1,4}$"
    )

    if re.fullmatch(bh_pattern, text):

        return {
            "valid": True,
            "type": "BH Series"
        }

    if (
        re.fullmatch(standard_pattern, text)
        and text[:2] in INDIAN_REGION_CODES
    ):

        return {
            "valid": True,
            "type": "Indian Standard"
        }

    return {
        "valid": False,
        "type": "Unrecognized Format"
    }