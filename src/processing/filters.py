import pandas as pd

def filter_periods_between(
    df: pd.DataFrame,
    start: str,
    end: str
) -> pd.DataFrame:
    """
    Filtra un DataFrame manteniendo solo las filas cuyo campo Periods
    esté comprendido entre dos fechas (inclusive).
    """
    df = df.copy()