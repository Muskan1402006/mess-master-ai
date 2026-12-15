import sqlite3

connection=sqlite3.connect("mess_master.db")


cursor=connection.cursor()

#create database table

cursor.execute("""
CREATE TABLE IF NOT EXISTS  DATASETS(
dataset_id INTEGER PRIMARY KEY AUTOINCREMENT,
dataset_name TEXT NOT NULL,
source_url TEXT,
license TEXT,
created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

# save changes
connection.commit()

print("DATASETS table created successfully!!!!")

cursor.execute("PRAGMA table_info(DATASETS)")

columns = cursor.fetchall()

for column in columns:
    print(column)
connection.close()