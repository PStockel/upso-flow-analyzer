#!/usr/bin/env python3
from pathlib import Path
import polars as pl


def load_all_parquet_union_schema(
    root_dir: str,
    pattern: str = "*.parquet",
) -> pl.DataFrame:
    """
    Liest alle Parquet-Dateien unterhalb von root_dir ein
    und gibt einen DataFrame zurück, dessen Schema die Vereinigung
    aller Spalten ist. Fehlende Spalten werden mit null gefüllt.
    """
    root = Path(root_dir)
    files = sorted(root.rglob(pattern))

    if not files:
        raise FileNotFoundError(f"Keine Parquet-Dateien gefunden unter: {root_dir}")

    lazy_frames = []
    for f in files:
        # Jede Datei als LazyFrame scannen
        lf = pl.scan_parquet(
            str(f),
            # falls einzelne Dateien extra Spalten haben, nicht meckern:
            extra_columns="ignore",          # zusätzliche Columns in *dieser* Datei ignoriert Polars intern
            allow_missing_columns=True,      # fehlende Columns werden später als null eingefügt
        )
        lazy_frames.append(lf)

    # Diagonales Concatenate: Vereinigung aller Spalten, fehlende Werte -> null
    combined_lf = pl.concat(lazy_frames, how="diagonal_relaxed")  # union der Schemas[web:42][web:45][web:52]

    # Jetzt wirklich lesen
    df = combined_lf.collect()
    return df


def main():
    # Passe den Pfad an deine Struktur an
    root_dir = "data/reference/XTO_Muller_DA70/converted"

    df = load_all_parquet_union_schema(root_dir)

    print(df.shape)
    print(df.columns)  # erste 20 Spalten zur Kontrolle
    # Hier kannst du weiter mit df arbeiten, z.B. speichern:
    # df.write_parquet("merged_all.parquet")

    asdf=0


if __name__ == "__main__":
    main()


