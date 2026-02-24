import io
import zipfile


def compress_files(clean_tables: dict) -> bytes:
    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as zf:
        for table_id, df in clean_tables.items():
            zf.writestr(
                f"{table_id}_clean.csv",
                df.to_csv(index=False).encode("utf-8"),
            )

    buffer.seek(0)
    return buffer.read()
