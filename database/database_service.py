import sqlite3

class DatabaseManager:

    def __init__(self):

        self.connection = sqlite3.connect(
            "database/predictions.db",
            check_same_thread=False
        )

        self.cursor = self.connection.cursor()

        self.create_table()

    def create_table(self):

        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tweet TEXT,
                sentiment TEXT,
                confidence REAL
            )
            """
        )

        self.connection.commit()

    def save_prediction(
        self,
        tweet,
        sentiment,
        confidence
    ):

        self.cursor.execute(
            """
            INSERT INTO predictions(
                tweet,
                sentiment,
                confidence
            )
            VALUES (?, ?, ?)
            """,
            (
                tweet,
                sentiment,
                confidence
            )
        )

        self.connection.commit()

    def get_all_predictions(self):

        self.cursor.execute(
            "SELECT * FROM predictions"
        )

        return self.cursor.fetchall()

    def delete_history(self):

        self.cursor.execute(
            "DELETE FROM predictions"
        )

        self.connection.commit()