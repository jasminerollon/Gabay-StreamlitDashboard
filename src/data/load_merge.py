from pathlib import Path

import pandas as pd

RAW = Path("data/raw")

FILES = {
    "rtf2": "FLEMMS_PUF_2024_Volume1_-_RTF2.CSV",    # literacy target, one row per person
    "member": "FLEMMS_PUF_2024_Volume1_-_MEMBER.CSV",
    "rtf1": "FLEMMS_PUF_2024_Volume1_-_RTF1.CSV",    # household assets, housing, 4Ps
    "rtf3": "FLEMMS_PUF_2024_Volume2_-_RTF3.CSV",    # internet use, digital skills, media
}

GEO = ["REG", "REG2", "PRV", "URBANITY"]  # repeated in every file

MEMBER_COLS = ["ETHNICITY", "MSTAT", "ATTEND_SCHOOL", "HGC_LEVEL", "ALS", "WORK",
               "WORK_CLASS", "WORK_TYPE_MAJOR", "DIFF_SEEING", "DIFF_HEARING",
               "DIFF_WALKING", "DIFF_REMEMBERING", "DIFF_SELFCARE", "DIFF_COMMUNICATING"]


def read(name):
    # every column is numeric; blanks (single spaces) become NaN
    df = pd.read_csv(RAW / FILES[name], dtype=str)
    return df.apply(pd.to_numeric, errors="coerce")


def merge_files():
    rtf2, member, rtf1, rtf3 = (read(k) for k in FILES)

    # study population: ages 10-64 with a valid literacy level
    df = rtf2[rtf2["AGE_F2"].between(10, 64) & rtf2["FLLEVEL"].isin([0, 1, 2, 3])].copy()
    n = len(df)

    df = df.merge(member[["HHID", "LNO"] + MEMBER_COLS], how="left", validate="one_to_one",
                  left_on=["HHID", "LNO_F2"], right_on=["HHID", "LNO"]).drop(columns="LNO")

    hh = rtf1.drop(columns=GEO + ["PSU_F1", "HH_RFACT"])
    df = df.merge(hh, on="HHID", how="left", validate="many_to_one")

    f3_cols = [c for c in rtf3 if c == "INTERNET" or c.startswith(("DSKILL_", "MM_"))]
    df = df.merge(rtf3[["HHID", "LNO_F3"] + f3_cols], how="left", validate="one_to_one",
                  left_on=["HHID", "LNO_F2"], right_on=["HHID", "LNO_F3"]).drop(columns="LNO_F3")

    assert len(df) == n, "merge changed the number of rows"
    return df