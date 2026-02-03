# Click Convert books; Create catalog of books in your calibre library to open the Generate catalog dialog window
# Export as .csv
# More info: https://www.mobileread.com/forums/showthread.php?t=118556

import pandas as pd
import matplotlib.pyplot as plt

# Create a DataFrame
df = pd.read_csv('Mis libros.csv', skipinitialspace=True)
df = df[df['#aleido'].notnull()]

# Rename some columns
df.rename(columns={'author_sort': 'author', 'title_sort': 'book', '#páginas': 'pages'}, inplace=True)

# Convert 'date read' to datetime
df['pubdate'] = pd.to_datetime(df['pubdate'], errors = 'coerce', utc=True)

# Extract the year from 'date read'
df['publication date'] = df['pubdate'].dt.year
print(df.head())

# Split the 'date read' column into multiple rows
df = df.assign(date_read=df['#aleido'].str.split(',')).explode('date_read')

# Convert 'date read' to integer
df['date_read'] = df['date_read'].astype(int)

# Calculate the number of books read per year
books_per_year = df['date_read'].value_counts().sort_index()

# Calculate the total number of pages read per year
pages_per_year = df.groupby('date_read')['pages'].sum()

# Calculate the average rating per year
average_rating_per_year = df.groupby('date_read')['rating'].mean()

# Split the 'genre' column into multiple rows for genre analysis only
df_genre = df.assign(genre=df['#tema'].dropna().str.split(',')).explode('genre')
df_genre['genre'] = df_genre['genre'].str.strip()

# Calculate the number of books read per genre (limit to top 10 genres)
books_per_genre = df_genre['genre'].value_counts().nlargest(10)

# Calculate the number of books read per genre per year
books_per_genre_year = df_genre.groupby(['date_read', 'genre']).size().unstack(fill_value=0)

# Calculate total number of books read (considering multiple readings)
total_books_read = df.drop_duplicates(subset=['book', 'date_read']).shape[0]

# Calculate total number of pages read (considering multiple readings)
total_pages_read = df.drop_duplicates(subset=['book', 'date_read'])['pages'].sum()

# Find the most common genre
most_common_genre = df_genre['genre'].mode()[0]

# Set a consistent color palette
colors = plt.cm.Pastel2.colors

# Plotting
fig, axs = plt.subplots(3, 2, figsize=(15, 15))

# Plot the number of books and pages read per year (top left)
ax1 = axs[0, 0]
ax2 = ax1.twinx()
ax1.bar(books_per_year.index - 0.2, books_per_year.values, width=0.4, label='Books Read', color=colors[0], alpha=0.9)
ax2.bar(pages_per_year.index + 0.2, pages_per_year.values, width=0.4, label='Pages Read', color=colors[1], alpha=0.9)
ax1.set_title('Number of Books and Pages Read Per Year')
ax1.set_xlabel('Year')
ax1.set_ylabel('Number of Books')
ax2.set_ylabel('Number of Pages')
ax1.legend(loc='upper left')
ax2.legend(loc='upper right')
ax1.grid(axis='y', linestyle='--', alpha=0.7)
ax1.set_xticks(books_per_year.index)
# Rotating X-axis labels
ax1.set_xticklabels(ax1.get_xticks(), rotation = 45)
fig.text(0.075, 0.9, f'Total Books Read: {total_books_read}\nTotal Pages Read: {total_pages_read}',
         horizontalalignment='left', verticalalignment='top',
         fontsize=10, bbox=dict(facecolor='white', alpha=0.5))

# Plot the average rating per year (middle left)
axs[1, 0].plot(average_rating_per_year.index, average_rating_per_year.values, marker='o', color=colors[2])
axs[1, 0].set_title('Average Rating Per Year')
axs[1, 0].set_xlabel('Year')
axs[1, 0].set_ylabel('Average Rating')
axs[1, 0].grid(axis='y', linestyle='--', alpha=0.7)
axs[1, 0].set_xticks(average_rating_per_year.index)
# Rotating X-axis labels
axs[1, 0].set_xticklabels(axs[1, 0].get_xticks(), rotation = 45)

# Plot the rating distribution per year as a bubble chart (bottom left)
rating_colors = plt.cm.tab20.colors[:6] # Different colors for each rating value
for rating in range(6): # Ratings are integers between 0 and 5
    count_per_year_rating = df[df['rating'] == rating]['date_read'].value_counts().sort_index()
    axs[2, 0].scatter(count_per_year_rating.index, [rating] * len(count_per_year_rating),
                      s=count_per_year_rating * 100, alpha=0.5, color=rating_colors[rating])

axs[2, 0].set_title('Rating Distribution Per Year')
axs[2, 0].set_xlabel('Year')
axs[2, 0].set_ylabel('Rating')
axs[2, 0].grid(axis='y', linestyle='--', alpha=0.7)
axs[2, 0].set_xticks(df['date_read'].unique())
axs[2, 0].set_xticklabels(axs[2, 0].get_xticks(), rotation = 45)

# Plot the genres read as a horizontal bar chart (top right)
axs[0, 1].barh(books_per_genre.index[::-1], books_per_genre.values[::-1], color=colors[:len(books_per_genre)])
axs[0, 1].set_title('Genres Read')
axs[0, 1].set_xlabel('Number of Books')
axs[0, 1].set_ylabel('Genre')
axs[0, 1].grid(axis='x', linestyle='--', alpha=0.7)
fig.text(0.97, 0.8, f'Most Common Genre: {most_common_genre}',
         horizontalalignment='right', verticalalignment='top',
         fontsize=10, bbox=dict(facecolor='white', alpha=0.5))

# Plot the histogram of books read by publication date (middle right)
axs[1, 1].hist(df['publication date'], bins=len(df['publication date'].unique()), color=colors[5])
axs[1, 1].set_title('Books Read by Publication Date')
axs[1, 1].set_xlabel('Publication Date')
axs[1, 1].set_ylabel('Count')
axs[1, 1].grid(axis='y', linestyle='--', alpha=0.7)
# axs[1, 1].set_xticks(df['publication date'].unique())

# Plot the scatter plot of publication date vs date read (bottom right)
pub_vs_read_count = df.groupby(['publication date', 'date_read']).size().unstack(fill_value=0)
for pub_date in pub_vs_read_count.index:
    axs[2, 1].scatter(pub_vs_read_count.columns.values.astype(int), [pub_date] * len(pub_vs_read_count.columns),
                      s=pub_vs_read_count.loc[pub_date] * 100, color=colors[3])

axs[2, 1].set_title('Publication Date vs Date Read')
axs[2, 1].set_xlabel('Date Read')
axs[2, 1].set_ylabel('Publication Date')
axs[2, 1].grid(axis='y', linestyle='--', alpha=0.7)
axs[2, 1].set_xticks(df['date_read'].unique())
axs[2, 1].set_xticklabels(axs[2, 1].get_xticks(), rotation = 45)


# plt.tight_layout()
plt.tight_layout(h_pad=3.5)  # Increase the vertical space between plots
plt.savefig("reading_stats_old.png", dpi=150, bbox_inches="tight")
plt.close()
