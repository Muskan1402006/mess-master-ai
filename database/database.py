import sqlite3

connection=sqlite3.connect("mess_master.db")


cursor=connection.cursor()

#create database table

cursor.execute("""
INSERT INTO DATASETS (dataset_name, source_url, license)
VALUES (?, ?, ?)
""", (
    "Indian Food Dataset Demo",
    "https://example.com/food-dataset",
    "To be verified"
))

# save changes
connection.commit()

print("dataset inserted successfully!!!!")



cursor.execute("SELECT * FROM DATASETS")

records = cursor.fetchall()


for record in records:
    print(record)
connection.close()