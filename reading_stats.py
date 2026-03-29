import pandas as pd
import matplotlib.pyplot as plt
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Union
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
DATA_DIR = Path("data")
CSV_FILE = DATA_DIR / "mis_libros.csv"

# -----------------------------
# Data loading & preparation
# -----------------------------
def load_data(csv_path: Union[str, Path]) -> pd.DataFrame:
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

def normalize_for_sort(text: str) -> str:
    if not isinstance(text, str):
        return ""

    # Quitar acentos
    text = unicodedata.normalize('NFD', text)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')

    return text.lower()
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

    # Pages per book per year
    pages_per_book_year = (
        unique_reads
        .groupby('read_year')['pages']
        .mean()
    )

    # Book age at reading
    df_age = df.copy()
    df_age['book_age'] = df_age['read_year'] - df_age['publication_year']
    book_age = df_age['book_age'].dropna()

    avg_book_age_per_year = (
        df_age.dropna(subset=['book_age'])
              .groupby('read_year')['book_age']
              .mean()
    )

    # Genre vs rating
    genre_rating = (
        df_genre.groupby('genre')['rating']
                .mean()
                .sort_values(ascending=False)
    )

    # Genre evolution
    top_genres = (
        df_genre['genre']
        .value_counts()
        .nlargest(10)
        .index
    )

    genre_year = (
        df_genre[df_genre['genre'].isin(top_genres)]
        .groupby(['read_year', 'genre'])
        .size()
        .unstack(fill_value=0)
    )

    # Text statistics
    longest_book = unique_reads.loc[unique_reads['pages'].idxmax()]
    
    most_read_author = (
        unique_reads['author']
        .value_counts()
        .idxmax()
    )
    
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
        'books_per_category': books_per_category,
        'pages_per_book_year': pages_per_book_year,
        'book_age': book_age,
        'avg_book_age_per_year': avg_book_age_per_year,
        'genre_rating': genre_rating,
        'genre_year': genre_year,
        'longest_book': longest_book,
        'most_read_author': most_read_author

    }

def autopct_with_counts(values):
    def _autopct(pct):
        total = sum(values)
        count = int(round(pct * total / 100.0))
        return f"{count} ({pct:.0f}%)"
    return _autopct


# -----------------------------
# Plotting
# -----------------------------
def plot_dashboard(stats: dict):
    df = stats['df']
    colors = plt.cm.Pastel2.colors # type: ignore

    fig, axs = plt.subplots(
        5, 2,
        figsize=(22, 18),
        constrained_layout=True
    )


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

    fig.text(
        0.08, 0.95,
        f"Total books read: {stats['total_books']}\n"
        f"Total pages read: {stats['total_pages']}\n"
        f"Most read author: {stats['most_read_author']}\n"
        f"Longest book: {stats['longest_book']['book']} "
        f"({int(stats['longest_book']['pages'])} pages)",
        ha='left',
        va='top',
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

    # --- Rating distribution ---
    rating_colors = plt.cm.tab20.colors[:6] # type: ignore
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

    # --- Pages per book ---
    axs[3, 0].plot(
        stats['pages_per_book_year'].index,
        stats['pages_per_book_year'].values,
        marker='o',
        color=colors[0]
    )

    axs[3, 0].set_title('Average Pages per Book per Year')
    axs[3, 0].set_xlabel('Read Year')
    axs[3, 0].set_ylabel('Pages')
    axs[3, 0].grid(axis='y', linestyle='--', alpha=0.7)

    # --- Rating per genre ---
    top_genre_rating = stats['genre_rating'].head(10)

    axs[4, 0].barh(
        top_genre_rating.index[::-1],
        top_genre_rating.values[::-1],
        color=plt.cm.Pastel2.colors # type: ignore
    )

    axs[4, 0].set_title('Average Rating by Genre')
    axs[4, 0].set_xlabel('Rating')
    axs[4, 0].grid(axis='x', linestyle='--', alpha=0.7)


    # --- Genres ---
    genre_colors = plt.cm.Pastel2.colors # type: ignore

    axs[0, 1].barh(
        stats['books_per_genre'].index[::-1],
        stats['books_per_genre'].values[::-1],
        color=genre_colors[:len(stats['books_per_genre'])]
    )

    axs[0, 1].set_title('Genres Read')
    axs[0, 1].set_xlabel('Number of Books')
    axs[0, 1].set_ylabel('Genre')
    axs[0, 1].grid(axis='x', linestyle='--', alpha=0.7)

    # --- Inset pie chart: Fiction vs Non-Fiction ---
    category_counts = stats.get('books_per_category', pd.Series())
    ficcion = category_counts.get('Ficción', 0)
    no_ficcion = category_counts.get('No Ficción', 0)

    if ficcion + no_ficcion > 0:
        ax_inset = inset_axes(
            axs[0, 1],
            width="55%",      # tamaño relativo
            height="55%",
            loc="lower right",
            borderpad=1.5
        )
        
        values = [ficcion, no_ficcion]

        ax_inset.pie(
            values,
            labels=["Ficción", "No ficción"],
            autopct=autopct_with_counts(values),
            startangle=90,
            colors=[colors[0], colors[1]],
            textprops={'fontsize': 8}
        )

        ax_inset.axis('equal')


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

    # --- Book age ---
    axs[3, 1].hist(
        stats['book_age'],
        bins=20,
        color=colors[1],
        alpha=0.8
    )

    axs[3, 1].set_title('Book Age When Read')
    axs[3, 1].set_xlabel('Years since publication')
    axs[3, 1].set_ylabel('Count')
    axs[3, 1].grid(axis='y', linestyle='--', alpha=0.7)

    # --- Genre evolution ---
    genre_year = stats['genre_year']

    axs[4, 1].stackplot(
        genre_year.index,
        genre_year.T,
        labels=genre_year.columns,
        alpha=0.4
    )

    axs[4, 1].set_title('Genre Evolution Over Time')
    axs[4, 1].set_xlabel('Read Year')
    axs[4, 1].set_ylabel('Books')
    axs[4, 1].legend(loc='upper left', fontsize=8)


    # Obtén la fecha actual en formato AAAAMMDD
    current_date = datetime.now().strftime("%Y%m%d")

    # Guarda el plot con el nombre que incluye la fecha
    output_file = OUTPUT_DIR / f"reading_stats_{current_date}.png"
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()

def normalize_genre(genre: str) -> str:
    return (
        genre.strip()
        .replace(' ', '_')
    )

# -----------------------------
# Org file
# -----------------------------

def generate_org(df: pd.DataFrame, output_path: Union[str, Path]):
    lines = []

    df_sorted = df.copy()
    df_sorted = df_sorted.sort_values(
        by='book',
        key=lambda col: col.map(normalize_for_sort)
    )

    grouped = df_sorted.groupby('book', sort=False)
    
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
