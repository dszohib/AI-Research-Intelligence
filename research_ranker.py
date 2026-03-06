def rank_results(df):

    df = df.copy()

    df["final_score"] = (
        df["impact_score"] * 0.6 +
        df["citations"] * 0.4
    )

    df = df.sort_values("final_score", ascending=False)

    return df