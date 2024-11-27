# Click Convert books↓Create catalog of books in your calibre library to open the Generate catalog dialog window.
# Export as .csv
# More info: https://www.mobileread.com/forums/showthread.php?t=118556

import pandas as pd
import matplotlib.pyplot as plt
from ast import literal_eval

# Sample data: Replace this with your actual data file path
data = {
    'book': ['Book A', 'Book B', 'Book C', 'Book D', 'Book E'],
    'genre': ['Fiction', 'Non-Fiction', 'Fiction', 'Science', 'Non-Fiction'],
    'date read': ['2022, 2023', '2022', '2022', '2023', '2023'],
    'rating': [4.5, 3.8, 4.0, 4.2, 3.9]
}

# Create a DataFrame
# df = pd.DataFrame(data)
df = pd.read_csv('Mis libros.csv')
df = df[df['#aleido'].notnull()]
print(df.head())

# Split the 'date read' column into multiple rows
# df = df.assign(date_read=df['date read'].str.split(',')).explode('date_read')

df['#aleido'] = df['#aleido'].apply(literal_eval) #convert to list type
df = df.explode('#aleido')

# Convert 'date read' to integer
df['date_read'] = df['#aleido'].astype(int)
print(df.head())
# Extract the year from 'date read'
df['year'] = df['date_read']

# Calculate the number of books read per year
books_per_year = df['year'].value_counts().sort_index()

# Calculate the average rating per year
average_rating_per_year = df.groupby('year')['rating'].mean()

# Split the 'date read' column into multiple rows
# df['tags'] = df['tags'].apply(literal_eval) #convert to list type
# df = df.assign(genre=df['tags'].str.split(',')).explode('tags')
df['genre'] = df['tags']

# Calculate the number of books read per genre per year
books_per_genre_year = df.groupby(['year', 'genre']).size().unstack(fill_value=0)

# Calculate total number of books read
total_books_read = len(df)

# Find the most common genre
most_common_genre = df['genre'].mode()[0]

# Plot the number of books read per year
plt.figure(figsize=(12, 8))

plt.subplot(3, 1, 1)
plt.bar(books_per_year.index, books_per_year.values, color='skyblue')
plt.title('Number of Books Read Per Year')
plt.xlabel('Year')
plt.ylabel('Number of Books')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.xticks(books_per_year.index)
plt.text(0.95, 0.95, f'Total Books Read: {total_books_read}',
         horizontalalignment='right', verticalalignment='top',
         transform=plt.gca().transAxes, fontsize=12, bbox=dict(facecolor='white', alpha=0.5))

# Plot the average rating per year
plt.subplot(3, 1, 2)
plt.plot(average_rating_per_year.index, average_rating_per_year.values, marker='o', color='green')
plt.title('Average Rating Per Year')
plt.xlabel('Year')
plt.ylabel('Average Rating')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.xticks(average_rating_per_year.index)

# Plot the genres read each year as a bubble chart
plt.subplot(3, 1, 3)
for genre in books_per_genre_year.columns:
    plt.scatter(books_per_genre_year.index, [genre] * len(books_per_genre_year),
                s=books_per_genre_year[genre] * 100, alpha=0.5, label=genre)

plt.title('Genres Read Per Year')
plt.xlabel('Year')
plt.ylabel('Genre')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.xticks(books_per_genre_year.index)
plt.legend(title='Genre')
plt.text(0.95, 0.95, f'Most Common Genre: {most_common_genre}',
         horizontalalignment='right', verticalalignment='top',
         transform=plt.gca().transAxes, fontsize=12, bbox=dict(facecolor='white', alpha=0.5))

plt.tight_layout()
plt.show()
