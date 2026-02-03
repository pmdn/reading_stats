import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path


OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
DATA_DIR = Path("data")
CSV_FILE = DATA_DIR / "mis_libros.csv"

# -----------------------------
# Data loading & preparation
# -----------------------------
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=',', skipinitialspace=True)

    df = normalize_columns(df)

    # Filter read books using state
    df = df[df['#leido'] == True].copy()

    # Normalize column names
    df = df.rename(columns={
        'author_sort': 'author',
        'title': 'book',
        '#paginas': 'pages',
        '#tema': 'theme',
        '#aleido': 'read_raw',
        '#categoria': 'category'
    })

    # Publication date
    df['pubdate'] = pd.to_datetime(df['pubdate'], errors='coerce', utc=True)
    df['publication_year'] = df['pubdate'].dt.year

    return df

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = (
        df.columns
        .str.lower()
        .str.strip()
        .str.replace('í', 'i')
        .str.replace('á', 'a')
        .str.replace('é', 'e')
        .str.replace('ó', 'o')
        .str.replace('ú', 'u')
    )
    return df

def prepare_read_years(df: pd.DataFrame) -> pd.DataFrame:
    """
    Explode read years (supports re-reads).
    '#aleido' contains one or more years separated by commas.
    """
    df = df.assign(
        read_year=df['read_raw'].astype(str).str.split(',')
    ).explode('read_year')

    df['read_year'] = df['read_year'].astype(int)

    return df


def explode_themes(df: pd.DataFrame) -> pd.DataFrame:
    df_theme = df[df['theme'].notna()].copy()
    df_theme = df_theme.assign(
        genre=df_theme['theme'].str.split(',')
    ).explode('genre')

    df_theme['genre'] = df_theme['genre'].str.strip()
    return df_theme


# -----------------------------
# Statistics
# -----------------------------
def compute_statistics(df: pd.DataFrame):
    books_per_year = df['read_year'].value_counts().sort_index()
    pages_per_year = df.groupby('read_year')['pages'].sum()
    avg_rating_per_year = df.groupby('read_year')['rating'].mean()

    # Remove duplicates for global totals
    unique_reads = df.drop_duplicates(subset=['book', 'read_year'])

    total_books = unique_reads.shape[0]
    total_pages = unique_reads['pages'].sum()

    # Genre stats
    df_genre = explode_themes(df)
    books_per_genre = df_genre['genre'].value_counts().nlargest(10)
    most_common_genre = (
        df_genre['genre'].mode()[0]
        if not df_genre.empty else None
    )

    books_per_category = unique_reads['category'].value_counts()
    
    return {
        'books_per_year': books_per_year,
        'pages_per_year': pages_per_year,
        'avg_rating_per_year': avg_rating_per_year,
        'books_per_genre': books_per_genre,
        'most_common_genre': most_common_genre,
        'total_books': total_books,
        'total_pages': total_pages,
        'df': df,
        'df_genre': df_genre,
        'books_per_category': books_per_category
    }


# -----------------------------
# Plotting
# -----------------------------
def plot_dashboard(stats: dict):
    df = stats['df']
    colors = plt.cm.Pastel2.colors

    fig, axs = plt.subplots(3, 2, figsize=(19, 10))

    # --- Books & pages per year ---
    ax1 = axs[0, 0]
    ax2 = ax1.twinx()

    ax1.bar(
        stats['books_per_year'].index - 0.2,
        stats['books_per_year'].values,
        width=0.4,
        label='Books Read',
        color=colors[0],
        alpha=0.9
    )

    ax2.bar(
        stats['pages_per_year'].index + 0.2,
        stats['pages_per_year'].values,
        width=0.4,
        label='Pages Read',
        color=colors[1],
        alpha=0.9
    )

    ax1.set_title('Books and Pages Read per Year')
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Books')
    ax2.set_ylabel('Pages')

    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    #ax1.set_xticks(stats['books_per_year'].index)
    #ax1.set_xticklabels(ax1.get_xticks(), rotation=45)

    fig.text(
        0.075, 0.85,
        f"Total Books Read: {stats['total_books']}\n"
        f"Total Pages Read: {stats['total_pages']}",
        fontsize=10,
        bbox=dict(facecolor='white', alpha=0.5)
    )

    # --- Average rating ---
    axs[1, 0].plot(
        stats['avg_rating_per_year'].index,
        stats['avg_rating_per_year'].values,
        marker='o',
        color=colors[2]
    )
    axs[1, 0].set_title('Average Rating per Year')
    axs[1, 0].set_xlabel('Year')
    axs[1, 0].set_ylabel('Rating')
    axs[1, 0].grid(axis='y', linestyle='--', alpha=0.7)
    #axs[1, 0].set_xticks(stats['avg_rating_per_year'].index)
    #axs[1, 0].set_xticklabels(axs[1, 0].get_xticks(), rotation=45)

    # --- Rating distribution ---
    rating_colors = plt.cm.tab20.colors[:6]
    for rating in range(6):
        counts = df[df['rating'] == rating]['read_year'].value_counts().sort_index()
        axs[2, 0].scatter(
            counts.index,
            [rating] * len(counts),
            s=counts * 100,
            alpha=0.5,
            color=rating_colors[rating]
        )

    axs[2, 0].set_title('Rating Distribution per Year')
    axs[2, 0].set_xlabel('Year')
    axs[2, 0].set_ylabel('Rating')
    axs[2, 0].grid(axis='y', linestyle='--', alpha=0.7)

    # --- Genres ---
    genre_colors = plt.cm.Pastel2.colors

    axs[0, 1].barh(
        stats['books_per_genre'].index[::-1],
        stats['books_per_genre'].values[::-1],
        color=genre_colors[:len(stats['books_per_genre'])]
    )

    axs[0, 1].set_title('Genres Read')
    axs[0, 1].set_xlabel('Number of Books')
    axs[0, 1].set_ylabel('Genre')
    axs[0, 1].grid(axis='x', linestyle='--', alpha=0.7)

    # if stats['most_common_genre']:
    #     fig.text(
    #         0.97, 0.8,
    #         f"Most Common Genre: {stats['most_common_genre']}",
    #         ha='right',
    #         fontsize=10,
    #         bbox=dict(facecolor='white', alpha=0.5)
    #     )
    if 'books_per_category' in stats and not stats['books_per_category'].empty:
        ficcion = stats['books_per_category'].get('Ficción', 0)
        no_ficcion = stats['books_per_category'].get('No Ficción', 0)
        fig.text(
            0.97, 0.8,
            f"Ficción: {ficcion} libros\nNo Ficción: {no_ficcion} libros",
            ha='right',
            fontsize=10,
            bbox=dict(facecolor='white', alpha=0.5)
    )

    # --- Publication year histogram ---
    years = df['publication_year'].dropna().astype(int)
    bins = sorted(years.unique())

    axs[1, 1].hist(
        years,
        bins=len(bins),
        color=colors[5]
    )

    axs[1, 1].set_title('Books Read by Publication Year')
    axs[1, 1].set_xlabel('Publication Year')
    axs[1, 1].set_ylabel('Count')
    axs[1, 1].grid(axis='y', linestyle='--', alpha=0.7)

    # --- scatter plot of publication date vs date read ---

    pub_vs_read = (
    df.groupby(['publication_year', 'read_year'])
      .size()
      .reset_index(name='count')
    )

    axs[2, 1].scatter(
        pub_vs_read['read_year'],
        pub_vs_read['publication_year'],
        s=pub_vs_read['count'] * 100,
        alpha=0.7,
        color=colors[3]
    )

    axs[2, 1].set_title('Publication Year vs Read Year')
    axs[2, 1].set_xlabel('Read Year')
    axs[2, 1].set_ylabel('Publication Year')
    axs[2, 1].grid(axis='y', linestyle='--', alpha=0.7)

    #axs[2, 1].set_xticks(sorted(df['read_year'].unique()))
    #axs[2, 1].set_xticklabels(axs[2, 1].get_xticks(), rotation=45)


    # Obtén la fecha actual en formato AAAAMMDD
    current_date = datetime.now().strftime("%Y%m%d")

    # Guarda el plot con el nombre que incluye la fecha
    plt.tight_layout(h_pad=2.5)
    output_file = OUTPUT_DIR / f"reading_stats_{current_date}.png"
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()

def normalize_genre(genre: str) -> str:
    return (
        genre.strip()
        .replace(' ', '_')
    )

def generate_org(df: pd.DataFrame, output_path: str):
    lines = []

    grouped = df.groupby('book')

    for book, g in grouped:
        row = g.iloc[0]

        # Años de lectura
        read_years = sorted(g['read_year'].unique())
        read_years_str = ', '.join(str(y) for y in read_years)

        # Géneros
        genres = []
        if pd.notna(row.get('theme')):
            genres = [
                normalize_genre(g)
                for g in row['theme'].split(',')
            ]
        genre_str = ', '.join(genres)

        lines.append(f"*** {book}")
        lines.append(":PROPERTIES:")
        lines.append(f":Título: {book}")
        # --- Serie (opcional) ---
        series = row.get('series')
        series_index = row.get('series_index')
        
        if pd.notna(series) and str(series).strip():
            lines.append(f":Serie: {series}")

            if pd.notna(series_index):
                lines.append(f":Núm_Serie: {int(series_index)}")

        lines.append(f":Autor: {row.get('author', '')}")
        lines.append(
            f":Año_Publicación: "
            f"{int(row['publication_year']) if pd.notna(row['publication_year']) else ''}"
        )
        lines.append(
            f":Páginas: "
            f"{int(row['pages']) if pd.notna(row['pages']) else ''}"
        )
        lines.append(f":Categoría: {row.get('category', '')}")
        lines.append(f":Género: {genre_str}")

        lines.append(
            f":Puntuación: "
            f"{int(row['rating']) if pd.notna(row['rating']) else ''}"
        )
        lines.append(f":Años_Lectura: {read_years_str}")
        lines.append(":END:")
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# -----------------------------
# Main
# -----------------------------
def main():
    df = load_data(CSV_FILE)
    df = prepare_read_years(df)
    stats = compute_statistics(df)
    plot_dashboard(stats)

    new_org = OUTPUT_DIR / "lecturas.org"
    generate_org(df, new_org)

if __name__ == '__main__':
    main()
