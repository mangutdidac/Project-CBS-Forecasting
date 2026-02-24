def select_available_columns(df, desired_columns):
    available = [c for c in desired_columns if c in df.columns]
    missing = list(set(desired_columns) - set(available))
    return df[available], missing
