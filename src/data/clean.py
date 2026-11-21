# Used to define the literacy level, so never allowed as predictors
LEAKAGE = ["READING", "WRITING", "COMPUTE", "COMPRE", "LLEVEL10OVER", "LLEVEL5OVER",
           "BLITERATE", "FLITERATE", "READING59", "WRITING59", "COMPUTE59", "LLEVEL59",
           "READ_IND_F2", "HGC_GRADE_F2", "RESULT_CODE_F2", "RESP_AGREE_F2"]


def clean(df):
    # yes/no questions: 1 = yes, 2 = no  ->  1 / 0
    yesno = [c for c in df if c.startswith(("HH_", "DSKILL_"))]
    yesno += ["BENEFICIARY_4PS", "ELECTRICITY", "ICT_EQUIP", "ODL_FAM", "INTERNET", "WORK"]
    for c in yesno:
        df[c] = df[c].map({1: 1, 2: 0})

    # digital skills were only asked of internet users: non-users score 0
    skills = [c for c in df if c.startswith("DSKILL_")]
    df["DSKILL_SCORE"] = df[skills].sum(axis=1, min_count=1)
    df.loc[df["INTERNET"] == 0, "DSKILL_SCORE"] = 0

    df["BELOW_FUNCTIONAL"] = (df["FLLEVEL"] < 3).astype(int)   # levels 0-2

    df = df.drop(columns=LEAKAGE)
    df = df.rename(columns={"AGE_F2": "AGE", "SEX_F2": "SEX", "REL_F2": "REL", "PSU_F2": "PSU",
                            "LNO_F2": "LNO", "HGC_LEVEL": "EDUC", "RESP_RFACT_F2": "WEIGHT"})
    df.columns = df.columns.str.lower()
    return df